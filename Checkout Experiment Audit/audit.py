"""Monte Carlo audit of three pre-specified checkout experiment policies."""
import csv
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

DAYS = 14
PER_ARM = 500
ALPHA = 0.05
RUNS = 100_000
SEED = 20261222
CONTROL = 0.05
SCENARIOS = {"no_change": CONTROL, "one_point_gain": 0.06}
LABELS = ("Final day", "Daily", "Adjusted daily")
OUT = Path(__file__).resolve().parent / "results"


def scores(a, b, visitors):
    """One-sided pooled score statistic for B > A. Columns are daily counts."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 2 or not a.size or visitors <= 0:
        raise ValueError("Expected matching trial-by-day arrays and positive traffic")
    for counts in (a, b):
        if counts.dtype.kind not in "iu" or counts.min() < 0 or counts.max() > visitors:
            raise ValueError("Daily conversions must be integer counts within traffic")
    a, b = a.cumsum(axis=1), b.cumsum(axis=1)
    n = visitors * np.arange(1, a.shape[1] + 1)
    pooled = (a + b) / (2 * n)
    se = np.sqrt(2 * pooled * (1 - pooled) / n)
    return np.divide((b - a) / n, se, out=np.zeros_like(se), where=se > 0)


def first_win(z, alpha=ALPHA):
    """Return one-based first win day or horizon + 1 for no win."""
    days = z.shape[1]
    normal = NormalDist()
    ordinary = z >= normal.inv_cdf(1 - alpha)
    adjusted = z >= normal.inv_cdf(1 - alpha / days)

    def first(mask):
        return np.where(mask.any(axis=1), mask.argmax(axis=1) + 1, days + 1)

    return {
        "Final day": np.where(ordinary[:, -1], days, days + 1),
        "Daily": first(ordinary),
        "Adjusted daily": first(adjusted),
    }


def interval(wins, runs):
    """95% Wilson interval for one Monte Carlo proportion."""
    z = NormalDist().inv_cdf(0.975)
    p = wins / runs
    d = 1 + z**2 / runs
    center = (p + z**2 / (2 * runs)) / d
    radius = z * np.sqrt(p * (1 - p) / runs + z**2 / (4 * runs**2)) / d
    return [float(max(0, center - radius)), float(min(1, center + radius))]


def simulate(rng, rate, runs=RUNS):
    # Share each simulated trajectory across rules, never across scenarios.
    shape = (runs, DAYS)
    a = rng.binomial(PER_ARM, CONTROL, size=shape)
    b = rng.binomial(PER_ARM, rate, size=shape)
    decisions = first_win(scores(a, b, PER_ARM))
    rows, metrics = [], {}
    for label, day in decisions.items():
        counts = np.bincount(day, minlength=DAYS + 2)
        cumulative = counts[1:DAYS + 1].cumsum()
        wins = int(cumulative[-1])
        metrics[label] = {
            "wins": wins,
            "rate": wins / runs,
            "mc_95": interval(wins, runs),
            "mean_days": float(np.minimum(day, DAYS).mean()),
        }
        for i, total in enumerate(cumulative, start=1):
            rows.append((label, i, int(counts[i]), int(total), total / runs))
    return metrics, rows


def plot(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    navy, orange, teal = "#163046", "#b03e1b", "#00756b"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.subplots_adjust(left=.08, right=.96, bottom=.23, top=.73, wspace=.30)
    fig.text(.04, .90, "The cost of checking a checkout test daily",
             fontsize=20, weight="bold", color=navy)
    fig.text(.04, .83, "Share of experiments declaring B a winner by each day  /  100,000 synthetic trials per scenario",
             color=navy, fontsize=11)
    for ax, scenario, title in zip(axes, SCENARIOS, ("No change   •   5% vs 5%", "Real gain   •   5% vs 6%")):
        ax.set_title(title, loc="left", color=navy, weight="bold", pad=12)
        if scenario == "no_change":
            ax.axhline(ALPHA, xmax=.8, ls=":", color="#89969e")
            ax.text(6, .057, "5% target", color=navy, fontsize=9)
        for label, color, marker in zip(LABELS, (navy, orange, teal), ("D", "o", "s")):
            series = [(r[1], r[-1]) for r in data[scenario]
                      if r[0] == label and (label != "Final day" or r[1] == DAYS)]
            x, y = zip(*series)
            ax.plot(x, y, marker=marker, ms=5, color=color, lw=2, label=label)
            ax.text(DAYS + .35, y[-1], f"{y[-1]:.1%}", va="center", color=color, weight="bold")
        ax.set(xlim=(.5, 16.7), ylim=(0, .24 if scenario == "no_change" else 1),
               xticks=[1, 3, 5, 7, 9, 11, 14], xlabel="Day")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=navy, pad=5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(OUT / "decisions.png", dpi=155)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    metrics, rows = {}, {}
    for scenario, rate in SCENARIOS.items():
        metrics[scenario], rows[scenario] = simulate(rng, rate)
    summary = dict(seed=SEED, trials_per_scenario=RUNS, days=DAYS, alpha=ALPHA,
                   visitors_per_arm_daily=PER_ARM, control=CONTROL,
                   variant=SCENARIOS, metrics=metrics)
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (OUT / "daily.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["scenario", "policy", "day", "first_wins", "cumulative_wins", "rate"])
        for scenario, records in rows.items():
            writer.writerows((scenario, *record) for record in records)
    plot(rows)


if __name__ == "__main__":
    main()
