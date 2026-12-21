import unittest
from forecast import predict, simulate, backtest, metrics, TEST


class ForecastTests(unittest.TestCase):
    def test_matching_weekdays(self):
        self.assertEqual(predict(list(range(28))), (21, 10.5))

    def test_short_history(self):
        with self.assertRaises(ValueError):
            predict([2]*27)

    def test_unseen_future(self):
        series = simulate()
        t = TEST+19
        changed = series[:t]+[9999]*(len(series)-t)
        for method in ('last_week','four_week'):
            self.assertEqual(backtest(series)[19][method], backtest(changed)[19][method])

    def test_absolute_error(self):
        self.assertEqual(metrics([dict(actual=12,last_week=8,four_week=13)]),
                         dict(last_week=4,four_week=1))

    def test_reproduction(self):
        self.assertEqual(simulate(), simulate())
        self.assertEqual(len(backtest(simulate())), 84)
