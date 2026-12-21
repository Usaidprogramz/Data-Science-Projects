"""One-day-ahead backtest for a simulated retailer. Python 3.12."""
import csv
import json
from datetime import date, timedelta
from pathlib import Path
from random import Random
from statistics import mean

START = date(2025, 1, 6)
SHIFT = 126
TEST = 84


def simulate(seed=42):
    rng = Random(seed)
    weekday = (95, 103, 98, 112, 129, 167, 145)
    return [max(0, round(weekday[t % 7] + 0.08*t + 38*(t >= SHIFT)
                         + rng.gauss(0, 12))) for t in range(168)]


def predict(history):
    """Calculate both forecasts before seeing today's observation."""
    if len(history) < 28:
        raise ValueError("Need four complete weeks")
    return history[-7], mean(history[-28::7])


def backtest(series):
    rows = []
    for t in range(TEST, len(series)):
        naive, smooth = predict(series[:t])
        rows.append(dict(day=str(START + timedelta(days=t)), actual=series[t],
                         last_week=naive, four_week=smooth))
    return rows


def metrics(rows):
    return {key: round(mean(abs(r[key]-r['actual']) for r in rows), 3)
            for key in ('last_week', 'four_week')}


def chart(summary):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="400" viewBox="0 0 840 400">',
             '<rect width="840" height="400" rx="22" fill="#091722"/>',
             '<g font-family="sans-serif" fill="#eaf6ff" font-size="17">',
             '<text x="38" y="48" font-weight="bold" font-size="26">Daily forecast error around a demand jump</text>',
             '<text x="38" y="80">Mean absolute error in simulated orders per day · Lower is better</text>']
    scale = 480 / max(max(row.values()) for row in summary.values())
    for i, (label, values) in enumerate(summary.items()):
        y = 124 + i*62
        parts.append(f'<text x="38" y="{y+13}">{label}</text>')
        for j, (value, color) in enumerate(zip(values.values(), ['#a99aff', '#67efdb'])):
            width = value*scale
            parts.append(f'<rect x="218" y="{y+j*22-11}" width="{width:.2f}" height="15" rx="4" fill="{color}"/>')
            parts.append(f'<text x="{228+width:.2f}" y="{y+j*22+2}">{value:.2f}</text>')
    parts.append('<text x="218" y="379" fill="#a99aff">Last week</text><text x="430" y="379" fill="#67efdb">Four-week average</text></g></svg>')
    return '\n'.join(parts)


def main():
    out = Path(__file__).parent / 'results'
    out.mkdir(exist_ok=True)
    series = simulate()
    rows = backtest(series)
    cut = SHIFT - TEST
    groups = {'All 84 days': rows, 'Before jump': rows[:cut],
              'First 14 days': rows[cut:cut+14], 'Next 28 days': rows[cut+14:]}
    summary = {name: metrics(group) for name, group in groups.items()}
    with (out/'forecasts.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (out/'metrics.json').write_text(json.dumps(summary, indent=2)+'\n')
    (out/'errors.svg').write_text(chart(summary)+'\n')
    print(summary)


if __name__ == '__main__':
    main()
