import unittest
import numpy as np
from analysis import START, STEPS, cusum, evaluate, first_alarm, simulate, threshold


class DetectorTests(unittest.TestCase):
    def test_cusum_against_online_loop(self):
        errors = np.random.default_rng(5).normal(size=(12, 90))
        expected = np.zeros_like(errors)
        for i, row in enumerate(errors):
            total = 0
            for j, x in enumerate(row):
                total = max(0, total + x - 0.1)
                expected[i, j] = total
        np.testing.assert_allclose(cusum(errors), expected, atol=1e-12)

    def test_no_lookahead(self):
        x = simulate(np.random.default_rng(92), 10, 0.01)
        np.testing.assert_allclose(cusum(x)[:, :180], cusum(x[:, :180]))

    def test_onset(self):
        x, y = [simulate(np.random.default_rng(32), 3, rate) for rate in [0, .01]]
        np.testing.assert_array_equal(x[:, :START], y[:, :START])
        np.testing.assert_allclose(y[:, START] - x[:, START], .01)

    def test_first_strict_crossing_or_sentinel(self):
        np.testing.assert_array_equal(first_alarm(np.array([[1, 2, 3], [1, 0, 0]]), 1), [1, 3])

    def test_day_level_calibration(self):
        days = np.zeros((101, 288))
        days[:, -1] = np.arange(101)
        self.assertEqual(threshold(days), 99)

    def test_early_and_missed_excluded_from_delay(self):
        x = np.zeros((4, STEPS))
        x[0, START-1] = x[1, START] = x[2, START+2] = 2
        m = evaluate(np.zeros_like(x), x, 1)
        self.assertEqual((m['early'], m['detected'], m['missed']), (1, 2, 1))
        self.assertEqual(m['median_minutes'], 5)
        self.assertIsNone(evaluate(x, x, 3)['median_minutes'])


if __name__ == '__main__':
    unittest.main()
