"""Allocate depot bikes before the morning rush using historical demand."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STATIONS = ("Campus", "Market", "Museum", "Harbor", "Park", "Hill", "Library", "West")
OPENING = np.array([5, 7, 6, 4, 6, 3, 4, 5])
DOCKS = np.array([16, 14, 12, 12, 12, 10, 10, 12])
SEED, TRAIN, TEST, BUDGET = 231226, 180, 90, 16
POLICIES = ("Even split", "Mean gap", "Stockout risk")


def simulate(seed=SEED, days=TRAIN + TEST):
    """Uncensored requests. A common multiplier links stations within a day."""
    rng = np.random.default_rng(seed)
    rates = np.array([13, 10, 4, 9, 7, 7, 5, 6])
    shape = np.array([40, 12, 8, 2, 3, 35, 20, 5])
    city = rng.gamma(25, 1 / 25, (days, 1))
    local = rng.gamma(shape, 1 / shape, (days, len(rates)))
    return rng.poisson(city * local * rates)


def allocate(history, opening, docks, budget, policy):
    """Choose a fixed daily delivery vector. Ties go to the first station."""
    if history.ndim != 2 or len(history) == 0 or history.shape[1:] != opening.shape:
        raise ValueError("Need one history column per station")
    if policy not in POLICIES or np.any(opening < 0) or np.any(opening > docks):
        raise ValueError("Check policy and opening inventory")
    if budget < 0 or budget > (docks - opening).sum():
        raise ValueError("Infeasible delivery budget")
    added = np.zeros_like(opening)
    mean = history.mean(axis=0)
    for _ in range(budget):
        stock = opening + added
        if policy == "Even split":
            score = -added
        elif policy == "Mean gap":
            score = mean - stock
        else:
            # One extra bike saves one trip exactly when demand exceeds stock.
            score = (history > stock).mean(axis=0)
        added[np.argmax(np.where(stock < docks, score, -np.inf))] += 1
    return added


def shortfall(requests, stock):
    return np.maximum(requests - stock, 0)


def evaluate(train, test, budget=BUDGET):
    plans = {p: allocate(train, OPENING, DOCKS, budget, p) for p in POLICIES}
    losses = {p: shortfall(test, OPENING + a) for p, a in plans.items()}
    report = {}
    for p, loss in losses.items():
        report[p] = dict(deliveries=plans[p].tolist(),
                         missed_by_station=loss.sum(axis=0).tolist(),
                         missed=int(loss.sum()),
                         missed_per_day=round(float(loss.sum() / len(test)), 3),
                         served_pct=round(float(100 * (1 - loss.sum() / test.sum())), 2))
    return report, losses


def paired_comparison(losses):
    """Pair by morning, resampling whole days to retain spatial dependence."""
    risk = losses["Stockout risk"].sum(axis=1)
    rng = np.random.default_rng(SEED + 1)
    indices = rng.integers(len(risk), size=(10000, len(risk)))
    output = {}
    for policy in POLICIES[:-1]:
        baseline = losses[policy].sum(axis=1)
        saved = baseline - risk
        interval = np.quantile(saved[indices].mean(axis=1), [.025, .975])
        output[policy] = dict(fewer_missed=int(saved.sum()),
                              reduction_pct=round(float(100 * saved.sum() / baseline.sum()), 2),
                              days_better=int((saved > 0).sum()),
                              days_tied=int((saved == 0).sum()),
                              saved_per_day_ci95=interval.round(3).tolist())
    return output


def plot(report, losses, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw={'width_ratios': [1, 1.35]})
    navy, teal = '#16354a', '#00796f'
    fig.subplots_adjust(left=.145, right=.93, top=.74, bottom=.18, wspace=.46)
    fig.text(.04, .91, 'Where do the extra bikes help?', fontsize=21, weight='bold', color=navy)
    fig.text(.04, .84, f'Synthetic bike network   /   {BUDGET} depot bikes each morning   /   {TEST} unseen mornings', color=navy, fontsize=12)
    a, b = axes
    values = [report[p]['missed_per_day'] for p in POLICIES]
    a.barh(POLICIES, values, color=['#879cac', navy, teal], height=.54)
    for i, x in enumerate(values):
        a.text(x + .25, i, f'{x:.2f}', va='center', color=navy, weight='bold')
    a.set_xlim(0, max(values)*1.32)
    a.set_title('Missed requests per morning', loc='left', weight='bold', color=navy)
    delta = (losses['Even split'] - losses['Stockout risk']).sum(axis=0)
    order = np.argsort(-delta)
    b.barh(np.array(STATIONS)[order], delta[order], color=np.where(delta[order] >= 0, teal, '#c1502a'), height=.62)
    b.axvline(0, color=navy, lw=.9)
    b.set_xlim(min(0, delta.min()) - 45, max(delta.max(), 0) + 75)
    for i, x in enumerate(delta[order]):
        b.text(x + (4 if x >= 0 else -4), i, f'{x:+d}', va='center', ha='left' if x >= 0 else 'right', color=navy)
    b.set_title('Risk vs even split: net rides', loc='left', weight='bold', color=navy)
    for ax in axes:
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=navy, pad=6)
        ax.grid(axis='x', alpha=.2)
        ax.set_axisbelow(True)
    fig.text(.04, .05, 'Teal shows the risk-based plan. Orange marks stations where that plan served fewer riders than an even split.', color=navy, fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    data = simulate()
    train, test = data[:TRAIN], data[TRAIN:]
    report, losses = evaluate(train, test)
    result = dict(seed=SEED, train_days=TRAIN, test_days=TEST, budget=BUDGET,
                  stations=STATIONS, opening=OPENING.tolist(), docks=DOCKS.tolist(),
                  test_requests=int(test.sum()), policies=report,
                  stockout_risk_vs=paired_comparison(losses))
    Path("results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot(report, losses, "comparison.png")


if __name__ == "__main__":
    main()
