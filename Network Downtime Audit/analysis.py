"""Audit downtime by site with SQLite windows and an independent coverage check."""
import csv
import json
import random
import sqlite3
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HORIZON = 30 * 24 * 60
SITES = 120
SEED = 281226
SQL = Path(__file__).with_name("merge.sql").read_text(encoding="utf-8")


def simulate(seed=SEED):
    """Generate base alerts first so monitor density never changes base coverage."""
    rng = random.Random(seed)
    base = []
    for site in range(1, SITES + 1):
        for _ in range(rng.randint(0, 6)):
            start = rng.randrange(-25, HORIZON)
            base.append((site, start, start + rng.randint(4, 25)))
    layers = [base]
    for _ in range(3):
        extra = []
        for site, lo, hi in base:
            left = rng.randrange(lo, hi)
            extra.append((site, left, rng.randint(left + 1, hi)))
        layers.append(extra)
    return layers


def episodes(rows, horizon, previous_only=False):
    """For the baseline change only the window aggregate to LAG."""
    query = SQL.replace("max(hi) OVER", "lag(hi) OVER") if previous_only else SQL
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE alerts(id INTEGER PRIMARY KEY, site INT, start_min INT, end_min INT)")
        db.executemany("INSERT INTO alerts(site,start_min,end_min) VALUES (?,?,?)", rows)
        return db.execute(query, {"horizon": horizon}).fetchall()
    finally:
        db.close()


def audit(rows, horizon=HORIZON, sites=SITES):
    raw = defaultdict(int)
    covered = defaultdict(set)
    for site, lo, hi in rows:
        if not 1 <= site <= sites or lo >= hi:
            raise ValueError("Invalid site or interval")
        minutes = range(max(0, lo), min(hi, horizon))
        raw[site] += len(minutes)
        covered[site].update(minutes)
    methods = []
    for previous_only in (True, False):
        totals = defaultdict(int)
        for site, _, lo, hi, _ in episodes(rows, horizon, previous_only):
            totals[site] += hi - lo
        methods.append(totals)
    lag, merged = methods
    result = []
    for site in range(1, sites + 1):
        if merged[site] != len(covered[site]):
            raise AssertionError(f"Minute coverage mismatch at site {site}")
        result.append(dict(site=site, raw=raw[site], lag=lag[site],
                           merged=merged[site], reference=len(covered[site])))
    return result


def monitoring_windows():
    """Simulated collector logs, independent of the outage generator."""
    for site in range(1, SITES + 1):
        if site == SITES:
            continue  # No telemetry at this site.
        if site % 3 == 0:
            yield site, 0, HORIZON
        else:
            gap_start = (site * 347) % (HORIZON - 1440) + 1
            yield site, 0, gap_start
            yield site, gap_start + (60 if site % 3 == 1 else 1440), HORIZON


def monitoring_report(alerts, windows, horizon=HORIZON, sites=SITES):
    """Measure service only within the union of valid observation windows."""
    if horizon <= 0 or sites <= 0:
        raise ValueError("Expected a positive horizon and site count")
    query = Path(__file__).with_name("coverage.sql").read_text(encoding="utf-8")
    db = sqlite3.connect(":memory:")
    try:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE sites(site INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO sites VALUES (?)", ((i,) for i in range(1, sites + 1)))
        for table, data in (("outages", alerts), ("windows", windows)):
            rows = list(data)
            if any(not 1 <= s <= sites or lo >= hi for s, lo, hi in rows):
                raise ValueError("Invalid site or interval")
            db.execute(f"CREATE TABLE {table}(site INT, lo INT, hi INT)")
            db.executemany(f"INSERT INTO {table} VALUES (?,?,?)",
                           ((s, lo, hi) for s, _, lo, hi, _ in episodes(rows, horizon)))
        return [dict(row) for row in db.execute(query, {"horizon": horizon})]
    finally:
        db.close()


def monitoring_summary(records):
    totals = {key: sum(r[key] for r in records)
              for key in ("observed_minutes", "up_minutes", "down_minutes", "unknown_minutes")}
    observed = totals["observed_minutes"]
    total = observed + totals["unknown_minutes"]
    return dict(**totals,
                monitoring_coverage_pct=round(100 * observed / total, 6),
                observed_availability_pct=round(100 * totals["up_minutes"] / observed, 6)
                if observed else None)


def breaches(minutes, horizon=HORIZON):
    # Exactly 99.9% availability meets the target.
    return minutes * 1000 > horizon


def summarize(records):
    summary = {}
    for method in ("raw", "lag", "merged", "reference"):
        summary[method] = {
            "site_minutes": sum(r[method] for r in records),
            "sites_over_budget": sum(breaches(r[method]) for r in records),
            "false_flags": sum(breaches(r[method]) and not breaches(r["reference"])
                               for r in records),
            "sites_with_wrong_minutes": sum(r[method] != r["reference"] for r in records)
        }
    return summary


def chart(runs):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9))
    fig.subplots_adjust(top=.73, bottom=.24, left=.09, right=.97, wspace=.29)
    fig.text(.04, .91, "More alerts, same downtime", fontsize=20, weight="bold", color="#102c40")
    fig.text(.04, .835, "120 simulated sites over 30 days   /   Each extra alert sits inside an existing outage.",
             fontsize=11, color="#385366")
    styles = [("raw", "Sum all alerts", "#b74721", "o"),
              ("lag", "Previous end", "#4550a0", "s"),
              ("merged", "Running maximum", "#007765", "D")]
    for ax, field, title in zip(axes, ("site_minutes", "false_flags"),
                                ("Total site-minutes", "Sites wrongly below 99.9% uptime")):
        for method, label, color, marker in styles:
            values = [run[method][field] for run in runs]
            ax.plot(range(4), values, color=color, label=label, lw=2.4, marker=marker)
            ax.text(3.13, values[-1], f"{values[-1]:,}", va="center", color=color, weight="bold")
        ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=13)
        ax.set(xticks=range(4), xlim=(-.15, 3.85), xlabel="Extra alerts per base alert")
        ax.grid(axis="y", alpha=.25)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig("downtime.png", dpi=160)
    plt.close(fig)


def main():
    rows, runs = [], []
    with open("site_minutes.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["extra", "site", "raw", "lag", "merged", "reference"])
        writer.writeheader()
        for extra, layer in enumerate(simulate()):
            rows.extend(layer)
            records = audit(rows)
            writer.writerows(dict(extra=extra, **record) for record in records)
            runs.append(dict(extra=extra, alerts=len(rows), **summarize(records)))
    output = dict(seed=SEED, sites=SITES, horizon_minutes=HORIZON, target_percent=99.9, runs=runs)
    records = monitoring_report(rows, monitoring_windows())
    with open("monitoring.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    output["monitoring"] = monitoring_summary(records)
    Path("results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    chart(runs)


if __name__ == "__main__":
    main()
