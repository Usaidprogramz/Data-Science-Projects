"""Independent geometry, optimization and holdout checks."""
from collections import deque
import unittest

import numpy as np

import analysis as a


class PlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counts = a.simulate()
        cls.walks = a.distances(a.NODES, a.SITES)
        cls.layouts = a.plans(cls.counts[:a.TRAIN], cls.walks)

    def test_formula_against_breadth_first_search(self):
        # Build the graph independently from the distance formula.
        streets = set(map(tuple, a.NODES))
        for j, site in enumerate(a.SITES):
            queue = deque([tuple(site)])
            steps = {tuple(site): 0}
            while queue:
                x, y = queue.popleft()
                for u, v in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
                    if (u, v) in steps or (u, v) not in streets:
                        continue
                    if {x, u} == {9, 10} and y != 7:
                        continue
                    steps[u, v] = steps[x, y] + 1
                    queue.append((u, v))
            np.testing.assert_array_equal(self.walks[:, j],
                                          [100 * steps[tuple(p)] for p in a.NODES])

    def test_bridge_and_detour(self):
        for row, expected in [(7, 100), (12, 1100)]:
            walk = a.distances(np.array([[9, row]]), np.array([[10, row]]))
            self.assertEqual(walk.item(), expected)

    def test_seed_and_totals(self):
        np.testing.assert_array_equal(self.counts, a.simulate())
        self.assertEqual(self.counts.shape, (84, 300))
        self.assertTrue(np.all(self.counts.sum(axis=1) == 250))

    def test_overlap_and_inclusive_threshold(self):
        masks = np.array([[500, 300], [501, 600], [0, 500]]) <= a.LIMIT
        self.assertEqual(a.covered(masks, (0, 1)).sum(), 2)

    def test_greedy_can_miss_best_pair(self):
        masks = np.array([[1,1,0], [1,0,1], [0,1,0], [0,0,1]], dtype=bool)
        weights = np.array([3, 3, 2, 2])
        self.assertEqual(a.choose(masks, weights, 2, "exact"), (1, 2))
        self.assertEqual(a.choose(masks, weights, 2, "greedy"), (0, 1))
        np.testing.assert_array_equal(weights, [3, 3, 2, 2])

    def test_bad_budget(self):
        for k in (0, 19):
            with self.assertRaises(ValueError):
                a.choose(self.walks <= 500, self.counts[0], k, "exact")

    def test_equal_budgets(self):
        for sites in self.layouts.values():
            self.assertEqual(len(sites), 4)
            self.assertEqual(len(set(sites)), 4)

    def test_training_objective(self):
        train = self.counts[:a.TRAIN].sum(axis=0)
        scores = {k: train @ a.covered(self.walks <= 500, s)
                  for k, s in self.layouts.items()}
        self.assertEqual(scores["Optimal walks"], max(scores.values()))

    def test_held_out_counts_and_sensitivity(self):
        expected = {"Individual rank": 4362, "Straight line": 4502,
                    "Grid without river": 5167, "Greedy walks": 5910, "Optimal walks": 5910}
        for name, sites in self.layouts.items():
            result = a.evaluate(self.counts, self.walks, sites)
            self.assertEqual(result["test_covered"], expected[name])
            shares = list(result["test_coverage_pct_by_metres"].values())
            self.assertEqual(shares, sorted(shares))
            self.assertEqual(shares[1], round(expected[name] / 70, 2))


if __name__ == "__main__":
    unittest.main()
