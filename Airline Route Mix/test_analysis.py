import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from analysis import compare, simulate, summarize


class RouteTests(unittest.TestCase):
    def test_reversal_by_hand(self):
        # A wins both routes (100 vs 90 and 60 vs 50) but flies
        # nine times as often as B on the more difficult route.
        result = compare([[10, 90], [90, 10]], [[10, 54], [81, 5]])
        assert_allclose(result["raw"], [64, 86])
        assert_allclose(result["pooled"], [80, 70])

    def test_weight_by_traffic_not_mean_of_shares(self):
        result = compare([[10, 10], [20, 60]], [[10, 5], [18, 30]])
        assert_allclose(result["pooled_weights"], [.3, .7])
        assert_allclose(result["pooled"], [65, 62])
        assert_allclose(result["equal"], [75, 70])

    def test_same_schedule(self):
        result = compare([[2, 8], [4, 16]], [[2, 4], [3, 9]])
        assert_allclose(result["raw"], result["pooled"])

    def test_reject_invalid_cells(self):
        for n, hits in [([[0], [1]], [[0], [1]]), ([[1], [1]], [[2], [0]]),
                        ([[1], [1]], [[-1], [0]]), ([[1]], [[1]]),
                        ([[2], [1]], [[np.nan], [0]]), ([[2], [1]], [[1]])]:
            with self.subTest(n=n, hits=hits), self.assertRaises(ValueError):
                compare(n, hits)

    def test_bootstrap_keeps_days_paired(self):
        n = np.full((5, 2, 3), 10)
        hits = np.broadcast_to(np.arange(5)[:, None, None], n.shape)
        result = summarize(n, hits, reps=100)
        for key in ("raw", "pooled", "equal"):
            assert_allclose(result[key]["ci95_pp"], [0, 0])

    def test_carrier_swap(self):
        n, hits = simulate()
        before = summarize(n, hits, reps=200)
        after = summarize(n[:, ::-1], hits[:, ::-1], reps=200)
        for key in ("raw", "pooled", "equal"):
            self.assertAlmostEqual(before[key]["gap_pp"], -after[key]["gap_pp"])
            assert_allclose(before[key]["ci95_pp"], -np.array(after[key]["ci95_pp"])[::-1])

    def test_reproducible_headline(self):
        n, hits = simulate()
        assert_array_equal((n, hits), simulate())
        self.assertEqual(n.sum(), 6565)
        result = summarize(n, hits, reps=100)
        assert_allclose(result["raw"]["rates_pct"], 100 * hits.sum((0, 2)) / n.sum((0, 2)))
        self.assertTrue(np.all(hits.sum(0)[0] / n.sum(0)[0] > hits.sum(0)[1] / n.sum(0)[1]))
        self.assertEqual(round(result["raw"]["gap_pp"], 2), -6.26)
        self.assertEqual(round(result["pooled"]["gap_pp"], 2), 4.09)


if __name__ == "__main__":
    unittest.main()
