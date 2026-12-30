"""Offline unit tests with small constructed cases of known behavior."""
import unittest
import tempfile
from pathlib import Path

import numpy as np

from analysis import DTYPE, load, parse, predict, split, summarize


class TestEstimates(unittest.TestCase):
    def setUp(self):
        self.train = np.array([("A", 2007, 180, 3000), ("A", 2008, 200, 3400),
                               ("B", 2007, 180, 3500), ("B", 2008, 200, 3900)], dtype=DTYPE)
        self.test = np.array([("A", 2009, 190, 3200), ("B", 2009, 190, 3700)], dtype=DTYPE)

    def test_missing_unused_field_retained(self):
        data, n = parse("year,species,sex,flipper_length_mm,body_mass_g\n"
                        "2007,A,NA,188,3550\n2008,B,male,NA,3700\n2009,B,female,191,NA\n")
        self.assertEqual((len(data), n), (1, 2))

    def test_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.csv"
            path.write_bytes(b"bad data")
            with self.assertRaisesRegex(ValueError, "pinned"):
                load(path)

    def test_time_split(self):
        train, test = split(np.concatenate([self.test, self.train]))
        np.testing.assert_array_equal(train, self.train)
        np.testing.assert_array_equal(test, self.test)

    def test_unseen_species_rejected(self):
        self.test["species"][0] = "C"
        with self.assertRaisesRegex(ValueError, "Species"):
            split(np.concatenate([self.train, self.test]))

    def test_known_linear_effects(self):
        pred, _, _ = predict(self.train, np.array([185, 185]), self.test["species"])
        np.testing.assert_allclose(pred["length + species"], [3100, 3600])
        np.testing.assert_allclose(pred["length"], [3350, 3350])
        np.testing.assert_allclose(pred["species median"], [3200, 3700])

    def test_no_test_mass_in_fit(self):
        def run():
            train, test = split(np.concatenate([self.train, self.test]))
            return predict(train, test["length"], test["species"])[0]
        original = run()
        self.test["mass"] += 500
        for key, values in run().items():
            np.testing.assert_array_equal(values, original[key])

    def test_weighting_and_pairing(self):
        test = self.test[[0, 0, 1]]
        preds = {"length": test["mass"] + [10, -20, 0],
                 "length + species": test["mass"] + [-5, 15, 20]}
        rows = summarize(test, preds)
        self.assertAlmostEqual(rows["All"]["mae_reduction_g"], -10 / 3)
        self.assertAlmostEqual(rows["A"]["bias_g"]["length"], -5)
        # Within each species the paired change is constant even though MAE varies.
        np.testing.assert_allclose(rows["All"]["paired_interval_g"], [-10 / 3] * 2)

    def test_singular_design_rejected(self):
        self.train["length"] = 195
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            predict(self.train, self.test["length"], self.test["species"])


if __name__ == "__main__":
    unittest.main()
