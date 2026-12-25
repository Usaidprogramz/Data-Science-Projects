import unittest

import numpy as np

import analysis as a


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.data = a.simulate(a.SEED, 1.0)

    def test_generator_is_seeded(self):
        for v, repeat in zip(self.data, a.simulate(a.SEED, 1.0)):
            np.testing.assert_array_equal(v, repeat)
        self.assertFalse(np.array_equal(self.data[0], a.simulate(a.SEED + 1, 1.0)[0]))

    def test_negative_control_only_removes_fault_effect(self):
        signal, y = self.data
        control, z = a.simulate(a.SEED, 0.0)
        np.testing.assert_array_equal(y, z)
        np.testing.assert_array_equal(signal[y == 0], control[y == 0])
        np.testing.assert_array_equal(signal[:, :, 3:], control[:, :, 3:])
        np.testing.assert_allclose(signal[y == 1, :, 0] - control[y == 1, :, 0], 1)

    def test_paired_cohorts(self):
        clean, shared = [a.split(*self.data, mode) for mode in (False, True)]
        self.assertEqual(len(set(clean[4]) & set(clean[5])), 0)
        self.assertEqual(set(shared[4]) & set(shared[5]), set(shared[5]))
        self.assertEqual(len(set(shared[4]) & set(clean[4])), 60)
        for i in (2, 3, 5):
            np.testing.assert_array_equal(clean[i], shared[i])
        for x, y, test, truth, train, query in (clean, shared):
            self.assertEqual(x.shape, (1200, 8))
            self.assertEqual(test.shape, (240, 8))
            self.assertEqual(len(np.unique(train)), 120)
            self.assertEqual(len(np.unique(query)), 60)
            self.assertEqual(y.sum(), 600)
            self.assertEqual(truth.sum(), 30)

    def test_no_duplicate_window_even_when_motors_overlap(self):
        ids = np.arange(self.data[0].size).reshape(self.data[0].shape)
        for mode in (False, True):
            x, _, test, *_ = a.split(ids, self.data[1], mode)
            self.assertEqual(np.intersect1d(x, test).size, 0)

    def test_scaling_is_fit_on_train_only(self):
        x, y, test, *_ = a.split(*self.data, False)
        for name in a.NAMES:
            model = a.fit_model(name, x, y)
            model.predict_proba(test + 100)
            np.testing.assert_allclose(model[0].mean_, x.mean(axis=0))

    def test_motor_scoring_and_constant_baseline(self):
        truth = np.array([0, 0, 1])
        self.assertEqual(a.score(np.zeros(12), truth), 50)
        self.assertEqual(a.score(np.array([.1]*8 + [.2, .6, .6, .6]), truth), 100)
        self.assertEqual(a.score(np.repeat([0, 1, 1], 4), truth), 75)

    def test_pairwise_differences(self):
        rows = [dict(scenario=s, knn_shared=v, knn_unseen=60, linear_shared=60,
                     linear_unseen=70) for s in a.SCENARIOS for v in (55, 85)]
        results = a.summarize(rows)["signal"]
        self.assertEqual(results["knn"]["paired_gap_pp"], 10)
        self.assertEqual(results["knn"]["shared_wins"], 1)
        self.assertEqual(results["linear"]["paired_gap_pp"], -10)


if __name__ == "__main__":
    unittest.main()
