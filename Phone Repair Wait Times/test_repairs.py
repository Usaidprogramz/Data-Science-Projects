import unittest

import numpy as np

from repairs import estimate, experiment, km, simulate, snapshot


class RepairTests(unittest.TestCase):
    def test_no_censoring_matches_empirical_fraction(self):
        age = np.full(4, 12)
        np.testing.assert_allclose(estimate(age, *snapshot(age, np.array([2, 6, 7, 8]))), .75)

    def test_censoring_and_ties(self):
        # Day 1: one event among four, then one leaves observation.
        # Day 2: one event among two. Survival = (3/4)(1/2).
        self.assertAlmostEqual(km(np.array([1, 1, 2, 3]),
                                  np.array([True, False, True, True]), 2), .625)

    def test_unknown_tail(self):
        self.assertTrue(np.isnan(km(np.array([1]), np.array([False]), 7)))
        self.assertEqual(km(np.array([1]), np.array([True]), 7), 1)

    def test_no_closed_tickets(self):
        age = np.array([7, 2])
        rates = estimate(age, *snapshot(age, np.array([10, 9])))
        self.assertTrue(np.isnan(rates[0]))
        np.testing.assert_allclose(rates[1:], 0)

    def test_hidden_future_cannot_change_estimates(self):
        age = np.array([1, 3, 7, 8])
        first = snapshot(age, np.array([2, 6, 7, 10]))
        second = snapshot(age, np.array([15, 23, 7, 14]))
        np.testing.assert_array_equal(estimate(age, *first), estimate(age, *second))
        np.testing.assert_allclose(estimate(age, *first), [1, .5, .5])

    def test_paired_experiment(self):
        age, before = simulate(np.random.default_rng(8))
        _, after = simulate(np.random.default_rng(8), True)
        np.testing.assert_array_equal(before[age > 7], after[age > 7])
        self.assertTrue(set(after - before) == {0, 7})

    def test_known_population_probability(self):
        expected = 100 * .75 * (1 - .7 ** 7)
        self.assertAlmostEqual(experiment(False, 200)["mean_actual_pct"], expected, delta=.5)

    def test_reproducible(self):
        self.assertEqual(experiment(True, 20), experiment(True, 20))


if __name__ == "__main__":
    unittest.main()
