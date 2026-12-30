"""Detect upward sensor drift using a co-located reference thermometer."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 301226
N = 2000
STEPS = 288
INTERVAL = 5
START = 144
ALLOWANCE = 0.10
RATE = 0.01


def simulate(rng, n=N, rate=0.0):
    """One row per independent day, one column per five-minute reading."""
    t = np.arange(STEPS)
    room = 3.0 + 0.6 * np.sin(2 * np.pi * t / 18)
    reference = room + rng.normal(0, 0.08, (n, STEPS))
    probe = room + rng.normal(0, 0.18, (n, STEPS))
    probe += rate * np.maximum(0, t - START + 1)
    return probe - reference


def cusum(errors, allowance=ALLOWANCE):
    # Subtract the running minimum, including the zero before the first sample.
    sums = np.cumsum(errors - allowance, axis=1)
    return sums - np.minimum.accumulate(np.minimum(sums, 0), axis=1)


def threshold(scores):
    return float(np.quantile(scores.max(axis=1), 0.99, method="higher"))


def first_alarm(scores, limit):
    hits = scores > limit
    return np.where(hits.any(axis=1), hits.argmax(axis=1), scores.shape[1])


def evaluate(healthy, drifting, limit):
    alarms = first_alarm(drifting, limit)
    early = alarms < START
    detected = (alarms >= START) & (alarms < STEPS)
    delays = INTERVAL * (alarms[detected] - START)
    return dict(limit=limit, false_alarms=int((first_alarm(healthy, limit) < STEPS).sum()),
                early=int(early.sum()), detected=int(detected.sum()),
                missed=int((alarms == STEPS).sum()),
                median_minutes=float(np.median(delays)) if delays.size else None,
                p90_minutes=float(np.percentile(delays, 90)) if delays.size else None)


def plot(metrics):
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    fig.set_facecolor("#0b1725")
    ax.set_facecolor("#0b1725")
    for y, (name, m), color in zip([1, 0], metrics.items(), ["#ffb373", "#54e5d0"]):
        med, p90 = m["median_minutes"], m["p90_minutes"]
        ax.hlines(y, 0, p90, color=color, lw=3)
        ax.scatter([med], [y], s=110, color=color)
        ax.scatter([p90], [y], s=100, color=color, marker="|")
        ax.text(med, y + .17, f"{med:g} min", color=color, ha="center", weight="bold")
        ax.text(p90 + 6, y, f"P90  {p90:g}", color="white", va="center")
    ax.set(yticks=[1, 0], yticklabels=list(metrics), ylim=(-.6, 1.65),
           xlim=(0, max(m["p90_minutes"] for m in metrics.values()) * 1.3))
    ax.set_xlabel("Minutes from first biased reading to first alarm on detected days", color="white")
    ax.set_title("Cold storage simulation   /   Median and 90th percentile delay",
                 loc="left", color="white", pad=14, weight="bold")
    ax.tick_params(colors="white", length=0, pad=9)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", alpha=.12)
    fig.savefig("delay.png", dpi=150)
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    calibration = simulate(rng)
    healthy = simulate(rng)
    drifting = simulate(rng, rate=RATE)
    metrics = {}
    for name, score in [("Single reading", lambda x: x), ("CUSUM", cusum)]:
        limit = threshold(score(calibration))
        metrics[name] = evaluate(score(healthy), score(drifting), limit)
    out = dict(seed=SEED, days_per_group=N, minutes_per_reading=INTERVAL,
               first_biased_index=START, drift_per_reading_c=RATE,
               allowance_c=ALLOWANCE, metrics=metrics)
    Path("results.json").write_text(json.dumps(out, indent=2) + "\n")
    plot(metrics)


if __name__ == "__main__":
    main()
