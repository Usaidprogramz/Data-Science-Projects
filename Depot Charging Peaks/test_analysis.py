import unittest

import numpy as np

from analysis import CAL, POWER, VANS, aggregate, evaluate, fit_threshold, score, simulate


class DepotTests(unittest.TestCase):
    def test_seed_and_physical_bounds(self):
        a, energy = simulate(days=15)
        np.testing.assert_array_equal(a, simulate(days=15)[0])
        self.assertTrue(((a >= 0) & (a <= VANS * POWER)).all())
        self.assertTrue(((energy >= VANS*POWER/2) & (energy <= VANS*POWER*1.5)).all())

    def test_energy_and_peak_order(self):
        kw, kwh = simulate(seed=33)
        last = kw.max(axis=1)
        for width in (15, 30, 60):
            means = aggregate(kw, width)
            np.testing.assert_allclose(means.sum(axis=1)*width/60, kwh)
            self.assertTrue((means.max(axis=1) <= last + 1e-9).all())
            last = means.max(axis=1)

    def test_boundary_pulse(self):
        # A half-hour burst split exactly across an hour boundary.
        kw = np.zeros((2, 120))
        kw[0, 45:75] = 500
        np.testing.assert_array_equal(aggregate(kw, 60), [[125,125],[0,0]])
        self.assertEqual(aggregate(kw, 15).max(), 500)

    def test_incomplete_block(self):
        with self.assertRaises(ValueError):
            aggregate(np.zeros((2, 61)), 60)

    def test_inclusive_limit_and_counts(self):
        counts = score(np.array([450, 400, 475, 0]), np.array([1,1,0,0], bool), 450)
        self.assertEqual(counts, dict(cutoff_kw=450, hits=1, missed=1,
                                      false_alarms=1, correct_negatives=1))

    def test_no_calibration_positives(self):
        with self.assertRaises(ValueError):
            fit_threshold(np.array([350]), np.array([False]))

    def test_test_days_cannot_change_cutoff(self):
        kw = np.full((CAL+2, 60), 500)
        kw[CAL:] = 0
        kw[CAL:, :15] = 450
        for result in evaluate(kw)['intervals'].values():
            self.assertEqual(result['calibrated']['cutoff_kw'], 500)
            self.assertEqual(result['calibrated']['missed'], 2)

    def test_published_benchmark(self):
        results = evaluate(simulate()[0])
        self.assertEqual(results['reference_days_at_or_above_limit'], 67)
        self.assertEqual(results['intervals']['60']['direct']['missed'], 64)
        self.assertEqual(results['intervals']['30']['calibrated']['false_alarms'], 10)
        for item in results['intervals'].values():
            for rule in ('direct', 'calibrated'):
                counts = item[rule]
                self.assertEqual(sum(v for k, v in counts.items() if k != 'cutoff_kw'), 245)


if __name__ == '__main__':
    unittest.main()
