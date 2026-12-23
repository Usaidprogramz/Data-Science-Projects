import itertools
import unittest

import numpy as np

from analysis import (BUDGET, DOCKS, OPENING, POLICIES, TRAIN, allocate,
                      evaluate, paired_comparison, shortfall, simulate)


class BikeTests(unittest.TestCase):
    def setUp(self):
        data = simulate()
        self.train, self.test = data[:TRAIN], data[TRAIN:]

    def test_repeatable_counts(self):
        np.testing.assert_array_equal(self.train, simulate()[:TRAIN])
        self.assertTrue(np.all(self.train >= 0))
        self.assertFalse(np.array_equal(self.train, simulate(4)[:TRAIN]))

    def test_shortage_boundary(self):
        np.testing.assert_array_equal(shortfall(np.array([1, 2, 5]), 2), [0, 0, 3])

    def test_policy_constraints(self):
        for policy in POLICIES:
            for n in (0, BUDGET, int((DOCKS - OPENING).sum())):
                delivery = allocate(self.train, OPENING, DOCKS, n, policy)
                self.assertEqual(delivery.sum(), n)
                self.assertTrue(np.all(delivery >= 0))
                self.assertTrue(np.all(delivery + OPENING <= DOCKS))
        np.testing.assert_array_equal(allocate(self.train, OPENING, DOCKS, 16, "Even split"), [2]*8)

    def test_invalid_budget(self):
        for n in (-1, 200):
            with self.assertRaises(ValueError):
                allocate(self.train, OPENING, DOCKS, n, POLICIES[-1])

    def test_risk_matches_exhaustive_optimum(self):
        history = np.array([[2, 3, 0], [1, 2, 2], [8, 1, 0], [3, 1, 4]])
        start = np.array([1, 0, 0])
        capacity = np.array([2, 3, 4])
        choices = list(itertools.product(range(2), range(4), range(5)))
        for n in range(9):
            best = min(shortfall(history, start + x).sum() for x in choices if sum(x) == n)
            chosen = allocate(history, start, capacity, n, "Stockout risk")
            self.assertEqual(shortfall(history, start + chosen).sum(), best)

    def test_holdout_cannot_change_plan(self):
        original, _ = evaluate(self.train, self.test)
        changed, _ = evaluate(self.train, self.test + np.arange(8) * 100)
        for p in POLICIES:
            self.assertEqual(original[p]["deliveries"], changed[p]["deliveries"])

    def test_accounting(self):
        results, losses = evaluate(self.train, self.test)
        pairs = paired_comparison(losses)
        for p in POLICIES:
            stock = OPENING + results[p]["deliveries"]
            served = np.minimum(self.test, stock).sum()
            self.assertEqual(results[p]["missed"], self.test.sum() - served)
            if p in pairs:
                diff = results[p]["missed"] - results["Stockout risk"]["missed"]
                self.assertEqual(pairs[p]["fewer_missed"], diff)


if __name__ == "__main__":
    unittest.main()
