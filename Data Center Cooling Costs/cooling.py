"""Paired synthetic operating budgets for a dual-mode data center."""
from dataclasses import dataclass
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 20270102
YEARS = 200
WATER_PRICE = 4.0  # USD per cubic metre
SWITCH = 2.0       # USD per transition
MODES = ("wet", "dry", "hybrid")


@dataclass(frozen=True)
class Hours:
    ambient_c: np.ndarray
    it_kwh: np.ndarray
    power_usd_kwh: np.ndarray


def simulate(seed, days=365):
    """One local hour per row. Persistent weather plus a posted daily tariff."""
    rng = np.random.default_rng(seed)
    day, hour = np.divmod(np.arange(24 * days), 24)
    anomaly = rng.normal(0, 3, days)
    for i in range(1, days):
        anomaly[i] = .8 * anomaly[i-1] + .6 * anomaly[i]
    cycle = np.cos(2 * np.pi * (hour - 15) / 24)
    summer = np.cos(2 * np.pi * (day - 200) / 365)
    temp = 22 + 10 * summer + 6 * cycle + anomaly[day] + rng.normal(0, .6, day.size)
    it = np.clip(1000 + 100 * cycle + rng.normal(0, 60, day.size), 700, 1300)
    tariff = np.where((hour >= 14) & (hour < 20), .19, .075)
    return Hours(temp, it, tariff)


def equipment(hours):
    """Return wet kWh, dry kWh and evaporative makeup water in m³."""
    temp, it, rate = hours.ambient_c, hours.it_kwh, hours.power_usd_kwh
    if (it.ndim != 1 or not it.size or temp.shape != it.shape or rate.shape != it.shape
            or not np.isfinite([temp, it, rate]).all() or (it <= 0).any() or (rate < 0).any()):
        raise ValueError("Expected aligned finite hours, positive load and nonnegative rates")
    heat = np.maximum(temp - 15, 0)
    wet = it * (.09 + .002 * heat)
    dry = wet + it * (.012 + .004 * heat)
    water = it * (1.2 + .015 * heat) / 1000
    return wet, dry, water


def dispatch(wet_bill, dry_bill, fee):
    """Switch only when this hour's saving alone pays the transition fee."""
    if fee < 0 or not np.isfinite(fee):
        raise ValueError("Invalid fee")
    gap = wet_bill - dry_bill
    # A decisive hour sets the mode. Carry that choice through ties and small gaps.
    # The first choice is free, as it is for either fixed mode.
    last = np.maximum.accumulate(np.where(np.abs(gap) > fee, np.arange(gap.size), 0))
    return gap[last] > 0


def budget(hours, price=WATER_PRICE, fee=SWITCH):
    if not np.isfinite(price) or price < 0:
        raise ValueError("Invalid water price")
    wet, dry, water = equipment(hours)
    rate = hours.power_usd_kwh
    use_dry = dispatch(wet * rate + price * water, dry * rate, fee)
    modes = (np.zeros_like(use_dry), np.ones_like(use_dry), use_dry)
    result = {}
    for name, mask in zip(MODES, modes):
        energy = np.where(mask, dry, wet)
        volume = float(water[~mask].sum())
        changes = int(np.count_nonzero(mask[1:] != mask[:-1]))
        electricity = float(energy @ rate)
        total = electricity + price * volume + fee * changes
        result[name] = dict(cooling_kwh=float(energy.sum()), makeup_m3=volume,
                            electricity_usd=electricity, water_usd=price * volume,
                            switches=changes, switching_usd=changes * fee,
                            dry_hours=int(mask.sum()), total_usd=total)
    return result


def crossover(hours):
    """Retrospective water price that equalizes the two fixed-mode bills."""
    wet, dry, water = equipment(hours)
    rate = hours.power_usd_kwh
    extra = dry - wet
    return dict(hourly_usd_m3=float(extra @ rate / water.sum()),
                flat_usd_m3=float(extra.sum() * rate.mean() / water.sum()))


def compare(rows):
    fixed = min(("wet", "dry"), key=lambda m: rows[m]["total_usd"])
    savings = rows[fixed]["total_usd"] - rows["hybrid"]["total_usd"]
    return fixed, savings


def scenario_summary():
    """Each draw pairs all modes on the same year. Quantiles describe this model only."""
    records = []
    for i in range(YEARS):
        hours = simulate(SEED + i)
        bills = budget(hours)
        fixed, saved = compare(bills)
        records.append(dict(seed=SEED+i, cheaper_fixed=fixed, savings_usd=saved,
                            water_saved_vs_wet_m3=bills["wet"]["makeup_m3"] -
                                                  bills["hybrid"]["makeup_m3"],
                            **crossover(hours)))
    with (ROOT / "annual.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return {key: np.percentile([r[key] for r in records], [5, 50, 95]).tolist()
            for key in records[0] if key not in ("seed", "cheaper_fixed")}


def chart(curve, bills, boundary):
    navy, teal, orange = "#122e49", "#007b74", "#bd5216"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw={"width_ratios":[1.5, 1]})
    fig.subplots_adjust(left=.085, right=.96, top=.71, bottom=.22, wspace=.35)
    fig.text(.045, .9, "What does it cost to save cooling water?", color=navy,
             fontsize=21, weight="bold")
    fig.text(.045, .825, "One simulated year   /   Same IT load and weather   /   USD 2 per mode change",
             color="#465d70", fontsize=11)
    for axis in (ax, bx):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=7, colors=navy)
        axis.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6ec")
    ax.set_title("Annual cooling cost (thousand USD)", loc="left", color=navy, pad=12)
    colors = [navy, orange, teal]
    for name, color, style in zip(MODES, colors, ["-", "--", "-"]):
        ax.plot([r["price"] for r in curve], [r[name] / 1000 for r in curve],
                label=name.title(), color=color, ls=style, lw=2.6)
    ax.axvline(boundary, color="#657789", ls=":", zorder=0)
    ax.text(boundary+.14, .95, f"Fixed modes tie\nat {boundary:.2f} USD/m³",
            transform=ax.get_xaxis_transform(), va="top", fontsize=9, color=navy)
    ax.set_xlim(0, 10)
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlabel("Water price (USD/m³)", labelpad=10, color=navy)
    bx.set_title("Water use at 4 USD/m³", loc="left", color=navy, pad=12)
    values = [bills[m]["makeup_m3"] for m in MODES]
    bx.barh([2,1,0], values, height=.47, color=colors)
    bx.set_yticks([2,1,0], [m.title() for m in MODES])
    bx.set_xlim(0, 1.36 * max(values))
    bx.set_xticks([])
    for y, value in zip([2,1,0], values):
        bx.text(value+220, y, f"{value:,.0f} m³", color=navy, va="center", fontsize=10)
    fig.text(.045, .047, "Site makeup water only. Costs include cooling power, water and transitions. Capital costs excluded.",
             color="#465d70", fontsize=10)
    fig.savefig(ROOT / "costs.png", dpi=160)
    plt.close(fig)


def main():
    hours = simulate(SEED)
    bills = budget(hours)
    fixed, saved = compare(bills)
    bounds = crossover(hours)
    curve = []
    for price in np.linspace(0, 10, 101):
        data = budget(hours, price)
        curve.append(dict(price=float(price), **{m:data[m]["total_usd"] for m in MODES}))
    sensitivity = []
    for fee in (0, 1, 2, 4, 8, 16):
        data = budget(hours, fee=fee)
        sensitivity.append(dict(fee_usd=fee, savings_vs_best_fixed_usd=compare(data)[1],
                                **data["hybrid"]))
    report = dict(seed=SEED, simulated_years=YEARS, water_usd_m3=WATER_PRICE,
                  fee_usd=SWITCH, base=bills, break_even=bounds, cheaper_fixed=fixed,
                  hybrid_savings_usd=saved, fee_sensitivity=sensitivity,
                  percentiles_05_50_95=scenario_summary(), price_curve_usd=curve)
    (ROOT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                       encoding="utf-8")
    chart(curve, bills, bounds["hourly_usd_m3"])


if __name__ == "__main__":
    main()
