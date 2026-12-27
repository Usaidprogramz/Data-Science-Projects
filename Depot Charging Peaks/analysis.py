"""Audit peak-demand alerts under time aggregation in a synthetic EV depot."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 20261227
LIMIT = 450  # kW, inclusive screening threshold
CAL = 120
DAYS = 365
VANS = 24
POWER = 25
START = 14  # first simulated hour
MINUTES = 480


def simulate(seed=SEED, days=DAYS):
    """Return minute-level site kW and independently computed session kWh."""
    rng = np.random.default_rng(seed)
    # The return wave moves relative to the hour boundary each day.
    center = rng.integers(180, 240, (days, 1))
    spread = rng.uniform(15, 55, (days, 1))
    arrivals = np.rint(rng.normal(center, spread, (days, VANS))).astype(int)
    arrivals = np.clip(arrivals, 0, MINUTES - 90)
    duration = rng.integers(30, 91, arrivals.shape)
    changes = np.zeros((days, MINUTES + 1), dtype=int)
    rows = np.arange(days)[:, None]
    np.add.at(changes, (rows, arrivals), POWER)
    np.add.at(changes, (rows, arrivals + duration), -POWER)
    return changes[:, :-1].cumsum(axis=1), duration.sum(axis=1) * POWER / 60


def aggregate(kw, minutes):
    """Fixed blocks aligned at the start of the window, never across days."""
    if kw.ndim != 2 or minutes <= 0 or kw.shape[1] % minutes:
        raise ValueError("Expected whole blocks within each day")
    return kw.reshape(len(kw), -1, minutes).mean(axis=2)


def fit_threshold(peaks, truth):
    """Highest inclusive cutoff retaining every positive calibration day."""
    if not truth.any():
        raise ValueError("No calibration days reached the reference threshold")
    return float(peaks[truth].min())


def score(peaks, truth, cutoff):
    alerted = peaks >= cutoff
    return dict(cutoff_kw=cutoff, hits=int((alerted & truth).sum()),
                missed=int((~alerted & truth).sum()),
                false_alarms=int((alerted & ~truth).sum()),
                correct_negatives=int((~alerted & ~truth).sum()))


def evaluate(load):
    ref = aggregate(load, 15).max(axis=1)
    truth = ref >= LIMIT
    test = truth[CAL:]
    report = dict(seed=SEED, calibration_days=CAL, test_days=len(test),
                  reference_days_at_or_above_limit=int(test.sum()), limit_kw=LIMIT,
                  intervals={})
    for width in (30, 60):
        peak = aggregate(load, width).max(axis=1)
        cutoff = fit_threshold(peak[:CAL], truth[:CAL])
        loss = ref[CAL:] - peak[CAL:]
        report['intervals'][str(width)] = dict(
            mean_peak_loss_kw=round(float(loss.mean()), 2),
            p90_peak_loss_kw=round(float(np.quantile(loss, .9)), 2),
            direct=score(peak[CAL:], test, LIMIT),
            calibrated=score(peak[CAL:], test, cutoff))
    # Use the first miss only as an illustration after scoring.
    peak = aggregate(load, 60).max(axis=1)
    missed = test & (peak[CAL:] < LIMIT)
    if missed.any():
        i = CAL + int(np.flatnonzero(missed)[0])
        report['example'] = dict(day=i + 1, quarter_hour_kw=float(ref[i]),
                                 hourly_kw=float(peak[i]))
    return report


def plot(load, report, output):
    navy, teal, amber = '#122f46', '#00796f', '#b4451b'
    fig, (ax, right) = plt.subplots(1, 2, figsize=(12, 5.2),
                                    gridspec_kw={'width_ratios': [1.3, 1]})
    fig.subplots_adjust(left=.075, right=.96, bottom=.21, top=.73, wspace=.38)
    fig.text(.045, .90, 'What hourly averages miss', size=21, weight='bold', color=navy)
    fig.text(.046, .825, f"Simulated depot  /  {VANS} vans  /  {report['test_days']} test days  /  "
             f"{report['reference_days_at_or_above_limit']} days reached {LIMIT} kW over 15 minutes", color=navy, size=11)
    day = report.get('example', {}).get('day', CAL + 1)
    for width, color in [(15, teal), (60, navy)]:
        values = aggregate(load[day-1:day], width)[0]
        ax.stairs(values, START + np.arange(len(values)+1)*width/60,
                  color=color, lw=2.6, label=f'{width} min')
    ax.axhline(LIMIT, color=amber, ls='--', label=f'{LIMIT} kW')
    ax.set(xticks=range(START, START + MINUTES//60 + 1), ylim=(0, VANS*POWER),
           xlabel='Hour of day', ylabel='Charging demand (kW)')
    ax.set_title(f'Day {day}   /   Same energy, different peaks', loc='left', color=navy, pad=12)
    ax.legend(frameon=False, ncol=3, loc='upper center', fontsize=9)
    labels = []
    for y, (width, rule) in enumerate([('60','direct'), ('60','calibrated'),
                                       ('30','direct'), ('30','calibrated')]):
        counts = report['intervals'][width][rule]
        labels.append(f"{width} min\n{rule}")
        for key, offset, color in [('missed', -.16, amber), ('false_alarms', .16, teal)]:
            val = counts[key]
            right.barh(y+offset, val, .29, color=color, label=key.replace('_',' ').title() if not y else None)
            right.text(val+1, y+offset, str(val), va='center', color=navy)
    right.set(yticks=range(4), yticklabels=labels, xlabel='Test days', ylim=(3.6,-.6))
    right.set_xlim(0, right.get_xlim()[1]*1.15)
    right.set_title('Alert errors by interval and rule', loc='left', color=navy, pad=12)
    right.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(.48,-.19))
    for a in (ax, right):
        a.spines[['top','right']].set_visible(False)
        a.tick_params(colors=navy, labelsize=9)
        a.grid(alpha=.15, axis='y' if a is ax else 'x')
        a.set_axisbelow(True)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    demand, energy = simulate()
    for width in (15, 30, 60):
        np.testing.assert_allclose(aggregate(demand, width).sum(axis=1)*width/60, energy)
    results = evaluate(demand)
    Path('results.json').write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')
    plot(demand, results, 'peaks.png')
