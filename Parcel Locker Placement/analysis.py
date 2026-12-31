"""Locate four lockers on a simulated street grid with one river crossing."""
from itertools import combinations, product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SEED = 73109
BLOCK = 100  # metres
RIVER = 9.5
BRIDGE = 7
BUDGET = 4
LIMIT = 500
NODES = np.array(list(product(range(20), range(15))))
SITES = np.array(list(product((2, 6, 9, 10, 13, 17), (2, 7, 12))))
DAYS = 84
TRAIN = 56
ORDERS = 250


def distances(nodes, sites, bridge=BRIDGE):
    """Shortest walks in metres. One east-west edge crosses at the bridge row."""
    x, y = nodes.T[:, :, None]
    u, v = sites.T
    across = (x < RIVER) != (u < RIVER)
    vertical = np.where(across, abs(y - bridge) + abs(v - bridge), abs(y - v))
    return BLOCK * (abs(x - u) + vertical)


def simulate(seed=SEED):
    """Sample daily counts from four residential clusters plus background demand."""
    rng = np.random.default_rng(seed)
    centers = np.array([(4, 6), (8, 12), (11, 11), (16, 3)])
    squared = ((NODES[:, None] - centers) ** 2).sum(axis=2)
    kernels = np.exp(-squared / (2 * 2.1**2))
    kernels /= kernels.sum(axis=0)
    counts = []
    for _ in range(DAYS):
        mix = rng.dirichlet([18, 14, 12, 11])
        p = 0.9 * (kernels @ mix) + 0.1 / len(NODES)
        counts.append(rng.multinomial(ORDERS, p))
    return np.array(counts)


def covered(mask, selected):
    return mask[:, list(selected)].any(axis=1)


def choose(mask, weights, k, method):
    """Break ties by ascending site index. Count each covered order once."""
    if not 1 <= k <= mask.shape[1]:
        raise ValueError("Invalid site budget")
    if method == "individual":
        return tuple(np.argsort(-(weights @ mask), kind="stable")[:k])
    if method == "greedy":
        chosen = []
        remaining = weights.copy()
        for _ in range(k):
            gains = remaining @ mask
            gains[chosen] = -1
            best = int(gains.argmax())
            chosen.append(best)
            remaining[mask[:, best]] = 0
        return tuple(chosen)
    if method == "exact":
        return max(combinations(range(mask.shape[1]), k),
                   key=lambda group: weights @ covered(mask, group))
    raise ValueError("Unknown method")


def plans(train, walks):
    weights = train.sum(axis=0)
    radial = BLOCK * np.linalg.norm(NODES[:, None] - SITES, axis=2)
    grid = BLOCK * np.abs(NODES[:, None] - SITES).sum(axis=2)
    return {
        "Individual rank": choose(walks <= LIMIT, weights, BUDGET, "individual"),
        "Straight line": choose(radial <= LIMIT, weights, BUDGET, "exact"),
        "Grid without river": choose(grid <= LIMIT, weights, BUDGET, "exact"),
        "Greedy walks": choose(walks <= LIMIT, weights, BUDGET, "greedy"),
        "Optimal walks": choose(walks <= LIMIT, weights, BUDGET, "exact"),
    }


def evaluate(counts, walks, selected):
    train, test = counts[:TRAIN], counts[TRAIN:]
    nearest = walks[:, list(selected)].min(axis=1)
    reached = nearest <= LIMIT
    daily = test @ reached / test.sum(axis=1)
    return {
        "sites_xy": SITES[list(selected)].tolist(),
        "train_covered": int(train.sum(axis=0) @ reached),
        "test_covered": int(test.sum(axis=0) @ reached),
        "daily_coverage_pct_p10_p90": np.round(np.percentile(100 * daily, [10, 90]), 2).tolist(),
        "test_coverage_pct_by_metres": {
            str(m): round(100 * int(test.sum(axis=0) @ (nearest <= m)) / int(test.sum()), 2)
            for m in (400, 500, 600)
        },
    }


def draw(test, walks, layouts, path):
    ink, teal, muted = "#132d46", "#007c76", "#8292a6"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.85))
    fig.subplots_adjust(left=.045, right=.955, top=.77, bottom=.16, wspace=.13)
    fig.text(.045, .91, "Four lockers, one footbridge", fontsize=23, weight="bold", color=ink)
    fig.text(.045, .85, f"Share of {test.sum():,} simulated test orders within a {LIMIT} m walk  /  {BLOCK} m per block",
             color=ink, fontsize=12)
    demand = test.sum(axis=0)
    for ax, name, title in zip(axes, ("Straight line", "Optimal walks"),
                               ("Plan using straight lines", "Plan using walking routes")):
        selected = list(layouts[name])
        hit = covered(walks <= LIMIT, selected)
        ax.set_title(f"{title}    {100 * (demand @ hit) / demand.sum():.1f}%",
                     loc="left", pad=12, fontsize=13, weight="bold", color=ink)
        ax.axvspan(RIVER - .22, RIVER + .22, color="#b3d8f4", lw=0)
        ax.plot([9, 10], [BRIDGE, BRIDGE], color=ink, lw=4)
        ax.scatter(*NODES.T, s=demand * 1.12, c=np.where(hit, teal, muted), linewidths=0)
        ax.scatter(*SITES[selected].T, marker="s", s=120, c="#ef8a31", edgecolors=ink)
        ax.set(xlim=(-.65, 19.65), ylim=(-.6, 14.6), aspect="equal")
        ax.axis("off")
    legend = [Line2D([], [], marker=m, linestyle="", color=c, markersize=8, label=t)
              for m, c, t in [("o", teal, "Within reach"), ("o", muted, "Beyond 500 m"),
                              ("s", "#ef8a31", "Locker"), ("_", ink, "Bridge")]]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, .061), labelcolor=ink)
    fig.text(.5, .033, "Dot area shows order volume. Both plans are scored on the same streets.",
             ha="center", color="#465b72", fontsize=10)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    counts = simulate()
    walks = distances(NODES, SITES)
    layouts = plans(counts[:TRAIN], walks)
    results = {name: evaluate(counts, walks, sites) for name, sites in layouts.items()}
    test = counts[TRAIN:]
    reference = results["Optimal walks"]["test_covered"]
    summary = {
        "seed": SEED, "train_days": TRAIN, "test_days": len(test),
        "train_orders": int(counts[:TRAIN].sum()), "test_orders": int(test.sum()),
        "walk_limit_m": LIMIT, "budget": BUDGET, "candidates": len(SITES),
        "plans": results,
        "additional_test_orders_with_walk_optimization": {
            name: reference - result["test_covered"] for name, result in results.items()
        }
    }
    Path("results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    draw(test, walks, layouts, "coverage.png")


if __name__ == "__main__":
    main()
