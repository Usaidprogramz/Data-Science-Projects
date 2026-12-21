"""Evaluate a fixed review budget on unseen handwritten digits."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def select(scores, budget):
    """Break ties by position, without consulting ground truth."""
    if not 0 <= budget <= len(scores):
        raise ValueError("Review budget outside batch size")
    return np.argsort(scores, kind="stable")[:budget]


def measure(scores, wrong, budget):
    review = select(scores, budget)
    captured = int(wrong[review].sum())
    errors = int(wrong.sum())
    auto = len(scores) - budget
    return {
        "reviewed": budget,
        "captured": captured,
        "random_expected": round(errors * budget / len(scores), 3),
        "remaining_errors": errors - captured,
        "auto_accuracy": round(1 - (errors - captured) / auto, 5) if auto else None,
    }


def run():
    digits = load_digits()
    train, test = train_test_split(
        np.arange(len(digits.target)), test_size=0.25,
        random_state=42, stratify=digits.target
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(digits.data[train], digits.target[train])
    probs = model.predict_proba(digits.data[test])
    pred = model.classes_[probs.argmax(axis=1)]
    scores = probs.max(axis=1)
    truth = digits.target[test]
    wrong = pred != truth
    budget = len(test) // 10
    order = select(scores, len(test))
    summary = dict(train=len(train), test=len(test), errors=int(wrong.sum()),
                   accuracy=round(accuracy_score(truth, pred), 5),
                   policy=measure(scores, wrong, budget))
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["dataset_index", "actual", "prediction", "score", "review"])
        for rank, i in enumerate(order):
            writer.writerow([test[i], truth[i], pred[i], round(scores[i], 8), int(rank < budget)])
    curve = [measure(scores, wrong, k) for k in range(0, len(test)//4+1)]
    with (out / "curve.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(curve[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(curve)
    chart(curve, budget, len(test))
    print(json.dumps(summary, indent=2))


def chart(curve, budget, n):
    """Write a dependency-free SVG with counts on the vertical axis."""
    top = max(1, curve[-1]["captured"])
    x = lambda k: 74 + 680*k/(n/4)
    y = lambda v: 336 - 230*v/top
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="420" viewBox="0 0 820 420">',
           '<rect width="820" height="420" rx="20" fill="#091722"/>',
           '<g fill="#e6f5ff" font-family="sans-serif" font-size="16">',
           '<text x="48" y="44" font-size="25" font-weight="bold">How many errors reach the review queue?</text>',
           '<text x="48" y="75" fill="#71f6da">Lowest confidence first</text>',
           '<text x="300" y="75" fill="#bfaaff">Random review (expected)</text>']
    for v in range(0, top+1, max(1, top//4)):
        svg.append(f'<path d="M74 {y(v)}H754" stroke="#263a47"/><text x="60" y="{y(v)+5}" text-anchor="end">{v}</text>')
    for pct in range(0, 26, 5):
        svg.append(f'<text x="{x(n*pct/100)}" y="363" text-anchor="middle">{pct}%</text>')
    for key, color in [("random_expected", "#bfaaff"), ("captured", "#71f6da")]:
        points = " ".join(f'{x(r["reviewed"]):.2f},{y(r[key]):.2f}' for r in curve)
        svg.append(f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="3"/>')
    hit = curve[budget]["captured"]
    svg.append(f'<path d="M{x(budget)} 336V{y(hit)}" stroke="#91adbd" stroke-dasharray="5 4"/>')
    svg.append(f'<circle cx="{x(budget)}" cy="{y(hit)}" r="6" fill="#fff"/>')
    svg.append(f'<text x="{x(budget)+15}" y="{y(hit)+25}">{hit} errors in {budget} reviews</text>')
    svg.append('<text x="414" y="399" text-anchor="middle">Share of test images reviewed</text></g></svg>')
    Path(__file__).with_name("results").joinpath("review.svg").write_text("\n".join(svg))


if __name__ == "__main__":
    run()
