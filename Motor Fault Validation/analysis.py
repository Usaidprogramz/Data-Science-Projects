"""Audit the effect of reusing motors across a fault classifier's split."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261225
REPEATS = 50
BLOCK = 60
TRAIN_WINDOWS = 10
QUERY_WINDOWS = 4
CHANNELS = 8
NAMES = {"knn": "5 nearest neighbors", "linear": "Logistic regression"}
SCENARIOS = {"signal": 1.0, "control": 0.0}


def simulate(seed, effect):
    """Dimensionless log vibration energies. Each block is class balanced."""
    rng = np.random.default_rng(seed)
    labels = np.concatenate([rng.permutation(np.arange(BLOCK) % 2) for _ in range(3)])
    signature = rng.normal(size=(len(labels), 1, CHANNELS))
    noise = rng.normal(scale=0.45, size=(len(labels), TRAIN_WINDOWS + QUERY_WINDOWS, CHANNELS))
    pattern = np.array([1.0, 0.8, 0.5, 0, 0, 0, 0, 0])
    windows = signature + noise + effect * labels[:, None, None] * pattern
    return windows, labels


def split(windows, labels, overlap):
    """Use identical queries. Swap a balanced block of training motors."""
    core, donors, query = np.split(np.arange(len(labels)), 3)
    train = np.concatenate([core, query if overlap else donors])
    x = windows[train, :TRAIN_WINDOWS].reshape(-1, CHANNELS)
    y = np.repeat(labels[train], TRAIN_WINDOWS)
    test = windows[query, TRAIN_WINDOWS:].reshape(-1, CHANNELS)
    return x, y, test, labels[query], train, query


def fit_model(name, x, y):
    if name == "knn":
        classifier = KNeighborsClassifier(n_neighbors=5, algorithm="kd_tree")
    elif name == "linear":
        classifier = LogisticRegression(C=1.0, max_iter=500)
    else:
        raise ValueError(name)
    return make_pipeline(StandardScaler(), classifier).fit(x, y)


def score(probability, truth):
    """Make one decision per motor using its mean fault probability."""
    predicted = probability.reshape(len(truth), QUERY_WINDOWS).mean(axis=1) >= 0.5
    sensitivity = predicted[truth == 1].mean()
    specificity = 1 - predicted[truth == 0].mean()
    return float(50 * (sensitivity + specificity))


def trial(seed, effect):
    windows, labels = simulate(seed, effect)
    results = {}
    for overlap, mode in [(False, "unseen"), (True, "shared")]:
        x, y, test, truth, train_ids, query_ids = split(windows, labels, overlap)
        if not overlap and np.intersect1d(train_ids, query_ids).size:
            raise ValueError("Motor overlap in deployment evaluation")
        for name in NAMES:
            model = fit_model(name, x, y)
            results[f"{name}_{mode}"] = score(model.predict_proba(test)[:, 1], truth)
    return results


def summarize(rows):
    summary = {}
    for scenario in SCENARIOS:
        selected = [r for r in rows if r["scenario"] == scenario]
        summary[scenario] = {}
        for name in NAMES:
            shared, unseen = (np.array([r[f"{name}_{m}"] for r in selected])
                              for m in ["shared", "unseen"])
            delta = shared - unseen
            summary[scenario][name] = {
                "shared_pct": round(float(shared.mean()), 3),
                "unseen_pct": round(float(unseen.mean()), 3),
                "paired_gap_pp": round(float(delta.mean()), 3),
                "gap_p10_p90_pp": np.percentile(delta, [10, 90]).round(3).tolist(),
                "shared_wins": int((delta > 1e-9).sum()),
            }
    return summary


def chart(summary, output):
    navy, teal, coral = "#10263e", "#00796d", "#bc4b29"
    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.subplots_adjust(left=.28, right=.94, top=.74, bottom=.23)
    fig.text(.05, .91, "Can the model spot a fault on a new motor?",
             fontsize=20, weight="bold", color=navy)
    fig.text(.05, .83, "Mean balanced accuracy across 50 simulated fleets   /   60 test motors per fleet",
             fontsize=12, color=navy)
    ax.axvline(50, color="#8997a5", linestyle="--", lw=1.2)
    ax.axhspan(-.5, 1.48, color="#f1f6fa")
    labels = []
    for i, (scenario, title) in enumerate([("signal", "Fault signal"), ("control", "No fault signal")]):
        for j, (name, model) in enumerate(NAMES.items()):
            y = 3 - 2*i - j
            labels.append(f"{model}\n{title}")
            values = summary[scenario][name]
            a, b = values["unseen_pct"], values["shared_pct"]
            ax.plot([a, b], [y, y], color="#bac8d4", lw=3, zorder=2)
            for val, color, align, shift, marker, label in [
                (a, teal, "right", -2.3, "o", "Unseen motors"),
                (b, coral, "left", 1.3, "D", "Shared motors")]:
                ax.scatter(val, y, color=color, s=90, marker=marker, zorder=3,
                           label=label if y == 3 else None)
                ax.text(val+shift, y, f"{val:.1f}%", color=color, ha=align,
                        va="center", weight="bold", fontsize=11)
    ax.set(yticks=[3, 2, 1, 0], yticklabels=labels, xlim=(40, 108), ylim=(-.5, 3.5),
           xticks=range(50, 101, 10))
    ax.tick_params(length=0, pad=10, labelsize=11, colors=navy)
    ax.spines[:].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(-.01, -.16), ncol=2,
              frameon=False, fontsize=11)
    fig.text(.05, .037, "Dashed line: always predict healthy (50%). Shared motors are an intentional leakage check.",
             color=navy, fontsize=10)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    out = Path(__file__).resolve().parent
    rows = [{"seed": seed, "scenario": scenario, **trial(seed, effect)}
            for seed in range(SEED, SEED + REPEATS)
            for scenario, effect in SCENARIOS.items()]
    with (out / "fleets.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: round(v, 6) if isinstance(v, float) else v
                          for k, v in row.items()} for row in rows)
    summary = summarize(rows)
    report = {"first_seed": SEED, "fleets": REPEATS, "train_motors": BLOCK*2,
              "test_motors": BLOCK, "always_healthy_pct": 50, "results": summary}
    payload = json.dumps(report, indent=2, allow_nan=False)
    (out / "results.json").write_text(payload + "\n", encoding="utf-8")
    chart(summary, out / "validation.png")
    print(payload)


if __name__ == "__main__":
    main()
