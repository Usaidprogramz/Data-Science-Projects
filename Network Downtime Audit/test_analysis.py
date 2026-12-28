import random
import unittest

from analysis import HORIZON, audit, breaches, episodes, simulate, summarize


class TestCoverage(unittest.TestCase):
    def test_nested_gap_traps_previous_end(self):
        data = [(1, 0, 20), (1, 2, 4), (1, 8, 12)]
        self.assertEqual(audit(data, 30, 1)[0],
                         dict(site=1, raw=26, lag=24, merged=20, reference=20))

    def test_outside_and_clipped(self):
        rows = [(1, -5, 0), (1, -2, 4), (1, 8, 13), (1, 10, 15)]
        self.assertEqual(episodes(rows, 10), [(1, 1, 0, 4, 1), (1, 2, 8, 10, 1)])

    def test_touching_ties_duplicate_and_independent_sites(self):
        rows = [(2, 1, 5), (1, 4, 8), (1, 0, 3), (1, 0, 4), (1, 0, 4)]
        want = [(1, 1, 0, 8, 4), (2, 1, 1, 5, 1)]
        self.assertEqual(episodes(rows, 10), want)
        self.assertEqual(episodes(rows[::-1], 10), want)

    def test_no_alerts(self):
        self.assertEqual(audit([], 60, 2)[1]["merged"], 0)

    def test_threshold(self):
        self.assertFalse(breaches(43))
        self.assertTrue(breaches(44))
        self.assertFalse(breaches(1, 1000))

    def test_invalid(self):
        for row in [(0, 0, 3), (1, 2, 2), (1, 6, 5)]:
            with self.assertRaises(ValueError):
                audit([row])

    def test_random_intervals_against_minute_scan(self):
        rng = random.Random(64)
        for _ in range(60):
            rows = []
            for _ in range(rng.randrange(40)):
                lo = rng.randrange(-10, 70)
                rows.append((rng.randint(1, 3), lo, lo + rng.randint(1, 18)))
            for record in audit(rows, 60, 3):
                count = sum(any(s == record["site"] and a <= m < b for s, a, b in rows)
                            for m in range(60))
                self.assertEqual(record["merged"], count)

    def test_extra_alerts_cannot_change_coverage(self):
        layers = simulate()
        baseline = [r["merged"] for r in audit(layers[0])]
        rows = []
        for layer in layers:
            rows.extend(layer)
            result = audit(rows)
            self.assertEqual([r["merged"] for r in result], baseline)
            self.assertEqual(summarize(result)["merged"]["false_flags"], 0)

    def test_published_scenario(self):
        stats = summarize(audit(sum(simulate(), []), HORIZON))
        self.assertEqual(stats["merged"]["site_minutes"], 5105)
        self.assertEqual(stats["merged"]["sites_over_budget"], 53)
        self.assertEqual([stats[m]["false_flags"] for m in ("raw", "lag")], [37, 7])


if __name__ == "__main__":
    unittest.main()
