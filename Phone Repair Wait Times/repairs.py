"""Estimate seven-day completion without reading future ticket outcomes."""
import json
from pathlib import Path

import numpy as np

SEED = 24122026
DAYS, DAILY, TARGET, REPS = 21, 40, 7, 1000
LABELS = ["Closed only", "Mature cohort", "Kaplan-Meier"]


def simulate(rng, slowdown=False):
    """At close of day 21, daily batches have 21 down to 1 days of exposure."""
    age = np.repeat(np.arange(DAYS, 0, -1), DAILY)
    # Same random draws in both scenarios. Only the recent parts mix changes.
    parts = rng.random(len(age)) < np.where((age <= 7) & slowdown, .80, .25)
    duration = rng.geometric(.30, len(age)) + 7 * parts
    return age, duration


def snapshot(age, duration):
    return np.minimum(age, duration), duration <= age


def km(time, done, horizon):
    """Discrete product limit. Completions precede censoring on tied days."""
    alive = 1.0
    for day in range(1, horizon + 1):
        risk = np.count_nonzero(time >= day)
        if risk == 0:
            return 1.0 if alive == 0 else np.nan
        alive *= 1 - np.count_nonzero((time == day) & done) / risk
    return 1 - alive


def estimate(age, time, done, horizon=TARGET):
    """Each method sees only age at cutoff and the ticket snapshot."""
    success = done & (time <= horizon)
    mature = age >= horizon
    return np.array([
        success[done].mean() if done.any() else np.nan,
        success[mature].mean() if mature.any() else np.nan,
        km(time, done, horizon),
    ])


def experiment(slowdown, reps=REPS):
    rng = np.random.default_rng(SEED)
    errors, truth, closed = [], [], []
    for _ in range(reps):
        age, duration = simulate(rng, slowdown)
        time, done = snapshot(age, duration)
        prediction = estimate(age, time, done)
        # Only score against eventual outcomes after computing the estimates.
        actual = (duration <= TARGET).mean()
        errors.append(100 * (prediction - actual))
        truth.append(actual)
        closed.append(done.sum())
    errors = np.array(errors)
    if not np.isfinite(errors).all():
        raise ValueError("Unsupported horizon in a simulated snapshot")
    metrics = {}
    for label, e in zip(LABELS, errors.T):
        metrics[label] = {
            "mean_estimate_pct": round(100 * np.mean(truth) + e.mean(), 3),
            "bias_pp": round(e.mean(), 3),
            "mae_pp": round(np.abs(e).mean(), 3),
            "error_p05_pp": round(np.quantile(e, .05), 3),
            "error_p95_pp": round(np.quantile(e, .95), 3),
        }
    return {"mean_actual_pct": round(100 * np.mean(truth), 3),
            "mean_closed": round(np.mean(closed), 2), "methods": metrics}


def plot(scenarios):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, mint, red = "#132c42", "#00776c", "#b64628"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    fig.subplots_adjust(left=.165, right=.965, top=.69, bottom=.25, wspace=.12)
    fig.text(.04, .88, "How far off is the seven-day repair rate?", size=21,
             weight="bold", color=ink)
    fig.text(.04, .79, f"Estimate minus actual completion rate, in percentage points   /   "
             f"{REPS:,} simulated shops per scenario", color=ink, size=11)
    for i, (ax, (name, data)) in enumerate(zip(axes, scenarios.items())):
        ax.set_title(name, loc="left", weight="bold", color=ink, pad=10)
        ax.axvline(0, color=ink, lw=1.2)
        for y, key in enumerate(LABELS):
            m = data["methods"][key]
            x = m["bias_pp"]
            color = [red, ink, mint][y]
            ax.hlines(y, m["error_p05_pp"], m["error_p95_pp"], lw=4, color=color)
            ax.scatter(x, y, s=90, color=color, edgecolor="white", zorder=3)
            ax.text(x, y-.18, f"{x:+.3f}", ha="center", weight="bold", color=color)
        ax.set_yticks(range(3), LABELS if not i else [""] * 3)
        ax.set_ylim(2.5, -.65)
        ax.margins(x=.15)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=9, colors=ink, labelsize=11)
        ax.grid(axis="x", color="#e6edf1")
        ax.set_axisbelow(True)
    fig.text(.04, .075, "Dots show mean error. Lines span the 5th to 95th percentiles. "
             "Values right of zero overstate performance.", size=10.5, color=ink)
    fig.savefig("errors.png", dpi=145)
    plt.close(fig)


def main():
    cases = {"Stable parts mix": experiment(False),
             "More parts delays in the final week": experiment(True)}
    report = {"seed": SEED, "days": DAYS, "tickets_per_day": DAILY,
              "horizon_days": TARGET, "replications_per_case": REPS,
              "scenarios": cases}
    Path("results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot(cases)


if __name__ == "__main__":
    main()
