import unittest

import numpy as np

from audit import DAYS, interval, scores, first_win, simulate


class CheckoutTests(unittest.TestCase):
    def test_hand_calculation(self):
        # One day, p_pool = 0.15, difference = 0.1, n = 100 per arm.
        z = scores([[10]], [[20]], 100)
        self.assertAlmostEqual(z[0, 0], 0.1 / (0.15 * 0.85 * 0.02)**0.5)
        np.testing.assert_allclose(scores([[20]], [[10]], 100), -z)

    def test_invalid_data(self):
        for a in ([[501]], [[-1]], [[0.5]], [[1, 1]]):
            with self.assertRaises(ValueError):
                scores(a, [[0]], 500)

    def test_degenerate_trials(self):
        for c in (0, 500):
            z = scores([[c, c]], [[c, c]], 500)
            self.assertTrue(np.all(z == 0))
            for d in first_win(z).values():
                self.assertEqual(d[0], 3)

    def test_transient_signal(self):
        z = np.array([[2., 0., 0.], [0., 3., 2.], [-4., 0., 0.]])
        d = first_win(z)
        np.testing.assert_array_equal(d["Daily"], [1, 2, 4])
        np.testing.assert_array_equal(d["Adjusted daily"], [4, 2, 4])
        np.testing.assert_array_equal(d["Final day"], [4, 3, 4])

    def test_no_lookahead(self):
        a = [[20, 14, 9]]
        early = scores(a, [[24, 20, 0]], 500)
        late = scores(a, [[24, 20, 500]], 500)
        np.testing.assert_array_equal(early[:, :2], late[:, :2])

    def test_single_look(self):
        for days in first_win(np.array([[1.64], [1.65]])).values():
            np.testing.assert_array_equal(days, [2, 1])

    def test_seed_and_accounting(self):
        def run():
            return simulate(np.random.default_rng(42), .06, 500)
        metrics, rows = run()
        self.assertEqual((metrics, rows), run())
        for label, result in metrics.items():
            series = [r for r in rows if r[0] == label]
            self.assertEqual(len(series), DAYS)
            self.assertEqual(sum(r[2] for r in series), result["wins"])
            self.assertEqual(series[-1][-1], result["rate"])
            self.assertLessEqual(result["wins"], metrics["Daily"]["wins"])
        self.assertEqual(metrics["Final day"]["mean_days"], DAYS)

    def test_wilson_interval(self):
        np.testing.assert_allclose(interval(50, 100), [.40383, .59617], atol=.00001)


if __name__ == "__main__":
    unittest.main()
