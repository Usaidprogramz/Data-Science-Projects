"""Compare fictional carriers on their own schedules and on identical routes."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROUTES = ("Coastal", "Inland", "Hub")
SEED = 20270101
DAYS = 90
REPS = 5000


def simulate(seed=SEED, days=DAYS):
    """Return integer arrays indexed by day, carrier (A, B), route."""
    rng = np.random.default_rng(seed)
    # A flies more often on the busy hub route. Both serve every route.
    flights = rng.poisson([[5, 9, 22], [19, 9, 4]], (days, 2, 3)) + 1
    weather = rng.normal(0, .04, (days, 1, 1))
    local = rng.normal(0, .02, (days, 1, 3))
    probability = np.array([.90, .80, .65]) + weather + local
    probability = probability + np.array([.04, 0])[None, :, None]
    return flights, rng.binomial(flights, np.clip(probability, 0, 1))


def compare(n, hits):
    """Aggregate counts (..., 2, routes). Rates are percentages."""
    n, hits = np.asarray(n), np.asarray(hits)
    if n.shape != hits.shape or n.ndim < 2 or n.shape[-2] != 2 or not n.shape[-1]:
        raise ValueError("Expected two aligned carriers and at least one route")
    if not (np.isfinite(n).all() and np.isfinite(hits).all()
            and (n > 0).all() and (hits >= 0).all() and (hits <= n).all()):
        raise ValueError("Check counts and common route support")
    rates = 100 * hits / n
    shares = n / n.sum(axis=-1, keepdims=True)
    pooled = n.sum(axis=-2) / n.sum(axis=(-2, -1))[..., None]
    return {
        "route_pct": rates,
        "own_weights": shares,
        "pooled_weights": pooled,
        "raw": (shares * rates).sum(axis=-1),
        "pooled": (pooled[..., None, :] * rates).sum(axis=-1),
        "equal": rates.mean(axis=-1),
    }


def summarize(flights, on_time, reps=REPS):
    point = compare(flights.sum(0), on_time.sum(0))
    days = len(flights)
    # Multiplicities of sampled dates preserve correlated weather across carriers.
    weights = np.random.default_rng(SEED + 1).multinomial(
        days, np.full(days, 1 / days), size=reps)
    boot = compare(*(np.einsum("bd,dcr->bcr", weights, a)
                     for a in (flights, on_time)))
    data = {"seed": SEED, "days": days, "bootstrap_reps": reps,
            "carriers": ["A", "B"], "routes": list(ROUTES),
            "flights": flights.sum(0).tolist(), "on_time": on_time.sum(0).tolist(),
            **{k: point[k].tolist() for k in ("route_pct", "own_weights", "pooled_weights")}}
    for k in ("raw", "pooled", "equal"):
        gaps = boot[k][:, 0] - boot[k][:, 1]
        a, b = point[k]
        data[k] = {"rates_pct": [float(a), float(b)], "gap_pp": float(a - b),
                   "ci95_pp": np.quantile(gaps, [.025, .975]).tolist()}
    return data


def chart(data, path):
    navy, teal, amber = "#132f46", "#00776d", "#ad4a0b"
    fig, ax = plt.subplots(figsize=(10, 5.4))
    fig.subplots_adjust(left=.29, bottom=.22, top=.76, right=.94)
    fig.text(.045, .89, "Who arrives on time more often?", fontsize=21,
             color=navy, weight="bold")
    fig.text(.046, .81, "Carrier A minus carrier B  /  percentage points",
             color=navy, fontsize=12)
    ax.axvline(0, color=navy, lw=1)
    keys = ["raw", "pooled", "equal"]
    for y, key in enumerate(keys):
        row = data[key]
        gap = row["gap_pp"]
        low, high = row["ci95_pp"]
        color = teal if gap >= 0 else amber
        ax.plot([0, gap], [y, y], lw=16, color=color, alpha=.16, solid_capstyle="butt")
        ax.errorbar(gap, y, xerr=[[gap-low], [high-gap]], fmt="o", color=color,
                    ms=8, capsize=7, lw=2)
        ax.text(gap, y-.22, f"{gap:+.2f}", color=color, weight="bold",
                ha="center", fontsize=12)
    ax.set(yticks=range(3), yticklabels=["Own schedules", "Same pooled mix", "Equal route weights"],
           ylim=(2.45, -.55), xlim=(-12, 9), xticks=range(-12, 10, 3))
    ax.tick_params(length=0, colors=navy, pad=9, labelsize=11)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=navy, alpha=.08)
    fig.text(.29, .105, "B ahead", color=amber, weight="bold")
    fig.text(.94, .105, "A ahead", color=teal, ha="right", weight="bold")
    fig.text(.046, .035, "Synthetic flights over 90 days. Whiskers show 95% paired day bootstrap intervals.",
             color=navy, fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    n, hits = simulate()
    data = summarize(n, hits)
    out = Path("results")
    out.mkdir(exist_ok=True)
    with (out / "daily.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["day", "carrier", "route", "arrivals", "on_time"])
        for d, c, r in np.ndindex(n.shape):
            writer.writerow([d + 1, "AB"[c], ROUTES[r], n[d,c,r], hits[d,c,r]])
    (out / "summary.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    chart(data, out / "comparison.png")


if __name__ == "__main__":
    main()
