import csv
import unittest
from pathlib import Path
import numpy as np
from review import select, measure


class ReviewTests(unittest.TestCase):
    def test_stable_order(self):
        np.testing.assert_array_equal(select([.99, .4, .4], 2), [1, 2])

    def test_invalid_budget(self):
        for k in (-1, 4):
            with self.assertRaises(ValueError):
                select([.1, .3, .9], k)

    def test_boundaries(self):
        errors = np.array([True, False])
        self.assertEqual(measure([.2, .9], errors, 0)["auto_accuracy"], .5)
        self.assertIsNone(measure([.2, .9], errors, 2)["auto_accuracy"])
        self.assertEqual(measure([.2, .9], errors, 1)["random_expected"], .5)

    def test_published_results(self):
        path = Path(__file__).parent / "results" / "predictions.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r["dataset_index"] for r in rows}), 450)
        scores = [float(r["score"]) for r in rows]
        self.assertEqual(scores, sorted(scores))
        errors = [r for r in rows if r["actual"] != r["prediction"]]
        self.assertEqual(len(errors), 10)
        self.assertEqual(sum(int(r["review"]) for r in rows), 45)
        self.assertEqual(sum(int(r["review"]) for r in errors), 7)
