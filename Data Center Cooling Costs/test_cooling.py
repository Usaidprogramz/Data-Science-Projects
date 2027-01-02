"""Check the decision rule against small, independently calculated cases."""
import unittest

import numpy as np

from cooling import Hours, SEED, budget, compare, crossover, dispatch, equipment, simulate


class CoolingTests(unittest.TestCase):
    def test_units(self):
        h = Hours(np.array([15.]), np.array([1000.]), np.array([.1]))
        wet, dry, water = equipment(h)
        np.testing.assert_allclose([wet[0], dry[0], water[0]], [90, 102, 1.2])
        self.assertAlmostEqual(budget(h, price=3)["wet"]["total_usd"], 12.60)

    def test_switch_cost_and_ties(self):
        # First hour is free. A gap equal to the fee keeps the current mode.
        wet = np.array([10, 8, 7, 11, 12, 13])
        dry = np.array([9, 10, 10, 10, 10, 10])
        np.testing.assert_array_equal(dispatch(wet, dry, 2), [1, 1, 0, 0, 0, 1])

    def test_no_lookahead(self):
        wet, dry, water = equipment(h := simulate(SEED, 5))
        a, b = wet*h.power_usd_kwh + 4*water, dry*h.power_usd_kwh
        full = dispatch(a, b, 2)
        for t in range(1, len(a)):
            np.testing.assert_array_equal(dispatch(a[:t], b[:t], 2), full[:t])

    def test_flat_tariff(self):
        h = simulate(105, 2)
        flat = Hours(h.ambient_c, h.it_kwh, np.full(48, .10))
        prices = crossover(flat)
        self.assertAlmostEqual(prices["hourly_usd_m3"], prices["flat_usd_m3"])

    def test_break_even(self):
        h = simulate(123)
        p = crossover(h)["hourly_usd_m3"]
        b = budget(h, p)
        self.assertAlmostEqual(b["wet"]["total_usd"], b["dry"]["total_usd"])
        self.assertEqual(compare(budget(h, p-.01))[0], "wet")
        self.assertEqual(compare(budget(h, p+.01))[0], "dry")

    def test_actual_transition_charges(self):
        h = Hours(np.array([15., 35., 15.]), np.full(3, 1000.), np.full(3, .1))
        # Dry, wet, dry. Electricity 10.2 + 13 + 10.2, water 6, transitions 4.
        hybrid = budget(h)["hybrid"]
        self.assertEqual(hybrid["switches"], 2)
        self.assertAlmostEqual(hybrid["total_usd"], 43.4)

    def test_zero_fee_matches_hourly_minimum(self):
        h = simulate(19)
        wet, dry, water = equipment(h)
        best = np.minimum(wet*h.power_usd_kwh + 4*water, dry*h.power_usd_kwh)
        self.assertAlmostEqual(best.sum(), budget(h, fee=0)["hybrid"]["total_usd"])

    def test_free_water(self):
        data = budget(simulate(47), price=0)
        self.assertEqual(data["hybrid"], data["wet"])
        self.assertEqual(data["dry"]["makeup_m3"], 0)

    def test_invalid_inputs(self):
        h = simulate(11, 1)
        with self.assertRaises(ValueError):
            budget(h, price=-1)
        with self.assertRaises(ValueError):
            budget(h, fee=float("nan"))
        with self.assertRaises(ValueError):
            budget(Hours(h.ambient_c, h.it_kwh, h.power_usd_kwh[:-1]))

    def test_replay(self):
        self.assertEqual(budget(simulate(81)), budget(simulate(81)))
        self.assertNotEqual(budget(simulate(81)), budget(simulate(82)))


if __name__ == "__main__":
    unittest.main()
