"""Compare mass estimators on a later season of Palmer penguin observations."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REV = "8957207b78d6ccd1b4654a9dd9c9041b657478ab"
URL = f"https://raw.githubusercontent.com/allisonhorst/palmerpenguins/{REV}/inst/extdata/penguins.csv"
SHA256 = "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93"
DTYPE = [("species", "U20"), ("year", int), ("length", float), ("mass", float)]
SEED = 3030
DRAWS = 10000


def parse(text):
    """Ignore missing values only in the fields used for this comparison."""
    rows = []
    skipped = 0
    for row in csv.DictReader(StringIO(text)):
        fields = [row[k] for k in ("species", "year", "flipper_length_mm", "body_mass_g")]
        if any(v in ("NA", "", None) for v in fields):
            skipped += 1
            continue
        species, year, length, mass = fields
        rows.append((species, int(year), float(length), float(mass)))
    data = np.array(rows, dtype=DTYPE)
    for key in ("length", "mass"):
        if not np.all(np.isfinite(data[key]) & (data[key] > 0)):
            raise ValueError(f"Invalid {key} measurement")
    return data, skipped


def load(path):
    if path is None:
        with urlopen(URL, timeout=30) as source:
            raw = source.read()
    else:
        raw = path.read_bytes()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("Input differs from the pinned CSV. Check the source and line endings.")
    return parse(raw.decode("utf-8"))


def split(data):
    train = data[np.isin(data["year"], [2007, 2008])]
    test = data[data["year"] == 2009]
    if not len(train) or not len(test) or len(train) + len(test) != len(data):
        raise ValueError("Expected training years 2007–08 and test year 2009")
    if set(train["species"]) != set(test["species"]):
        raise ValueError("Species must be represented in both periods")
    return train, test


def predict(train, length, species):
    """Fit on training records only. No test mass argument is accepted."""
    labels = np.unique(train["species"])
    if not set(species) <= set(labels):
        raise ValueError("Unknown species")
    medians = {s: np.median(train["mass"][train["species"] == s]) for s in labels}
    preds = {"species median": np.array([medians[s] for s in species])}
    fits = {}

    def design(x, group, adjusted):
        # Center at a fixed 200 mm. First species is the reference category.
        columns = [np.ones(len(x)), x - 200.]
        if adjusted:
            columns.extend(group == s for s in labels[1:])
        return np.column_stack(columns)

    for name, adjusted in [("length", False), ("length + species", True)]:
        matrix = design(train["length"], train["species"], adjusted)
        coef, _, rank, _ = np.linalg.lstsq(matrix, train["mass"], rcond=None)
        if rank != matrix.shape[1]:
            raise ValueError("Training design is rank deficient")
        preds[name] = design(length, species, adjusted) @ coef
        fits[name] = {
            "slope_g_per_mm": float(coef[1]),
            "mass_at_200_mm_g": dict(zip(labels, (design(np.full(len(labels), 200),
                                                       labels, adjusted) @ coef).tolist())),
        }
    return preds, fits, medians


def summarize(test, preds):
    error = {name: pred - test["mass"] for name, pred in preds.items()}
    masks = {s: test["species"] == s for s in np.unique(test["species"])}
    masks["All"] = np.ones(len(test), dtype=bool)
    # A positive difference favors adding species. Resample matched differences,
    # preserving the number of test birds per species in each overall draw.
    delta = np.abs(error["length"]) - np.abs(error["length + species"])
    rng = np.random.default_rng(SEED)
    draws = {s: rng.choice(delta[m], size=(DRAWS, m.sum())).mean(axis=1)
             for s, m in masks.items() if s != "All"}
    draws["All"] = sum(d * masks[s].mean() for s, d in draws.items())
    results = {}
    for s, mask in masks.items():
        results[s] = {
            "n": int(mask.sum()),
            "mae_g": {k: float(np.abs(v[mask]).mean()) for k, v in error.items()},
            "bias_g": {k: float(v[mask].mean()) for k, v in error.items()},
            "mae_reduction_g": float(delta[mask].mean()),
            "paired_interval_g": np.percentile(draws[s], [2.5, 97.5]).tolist(),
        }
    return results


def analyze(data, skipped):
    train, test = split(data)
    preds, fits, medians = predict(train, test["length"], test["species"])
    report = {"source": URL, "sha256": SHA256, "excluded": skipped,
              "train_n": len(train), "train_years": [2007, 2008], "test_year": 2009,
              "training_medians_g": medians, "fits": fits, "seed": SEED,
              "bootstrap_draws": DRAWS, "evaluation": summarize(test, preds)}
    return report


def plot(report, destination):
    """Combine an error table and a paired confidence interval plot."""
    rows = report["evaluation"]
    navy, teal, grey, line = "#122E43", "#006D63", "#456078", "#D8E3E6"
    fig = plt.figure(figsize=(12, 5.8), facecolor="#F8FBFC")
    fig.text(.04, .92, "PALMER ARCHIPELAGO    /    2009 TEST SEASON", color=teal,
             weight="bold", size=11)
    fig.text(.04, .82, "Which penguins benefit from adding species?",
             size=23, weight="bold", color=navy)
    fig.text(.04, .75, "Mean absolute error (g)   ·   lower is better", color=grey, size=12)
    fig.text(.56, .75, "Error reduction (g)   ·   positive favors species",
             color=grey, size=12)
    ax = fig.add_axes([.56, .23, .4, .45], facecolor="none")
    ax.set(xlim=(-60, 245), ylim=(-.5, 3.5), yticks=[], xticks=range(-50, 241, 50))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=grey, pad=8)
    ax.grid(axis="x", color=line, lw=.8)
    ax.axvline(0, color=grey, lw=1.5)
    for col, label in zip([.205, .313, .455], ["Median¹", "Length", "Length + species"]):
        fig.text(col, .682, label, ha="center", weight="bold", size=10, color=grey)
    for y, name in enumerate(["Gentoo", "Chinstrap", "Adelie", "All"]):
        row = rows[name]
        pos = .23 + (y + .5) * .45 / 4
        label = "Adélie" if name == "Adelie" else name
        fig.text(.04, pos, f"{label} ({row['n']})", va="center", weight="bold",
                 color=navy, size=11.5)
        for col, key in zip([.205, .313, .455], ["species median", "length", "length + species"]):
            fig.text(col, pos, f"{row['mae_g'][key]:.1f}", va="center", ha="center",
                     size=12, color=teal if key == "length + species" else navy)
        lo, hi = row["paired_interval_g"]
        value = row["mae_reduction_g"]
        color = teal if value > 0 else "#AA481D"
        ax.plot([lo, hi], [y, y], lw=3, color=color, solid_capstyle="round")
        ax.scatter(value, y, s=100, color=color, edgecolor="white", zorder=4)
        ax.text(hi + 6, y, f"{value:+.1f}", color=color, va="center", weight="bold")
    fig.text(.04, .107, "¹ Training median for each species. Both regressions use flipper length. "
             "Lines show 95% paired bootstrap intervals.", size=10.5, color=grey)
    fig.text(.04, .055, "Source: Palmer Station LTER and K. Gorman via palmerpenguins   /   "
             "Training years 2007–08   /   Counts in parentheses", size=10, color=grey)
    fig.savefig(destination, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Local copy of the pinned CSV")
    args = parser.parse_args()
    report = analyze(*load(args.csv))
    plot(report, "errors.png")
    Path("results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                    encoding="utf-8")
    print(json.dumps(report["evaluation"]["All"], indent=2))
