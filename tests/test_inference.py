"""Analytic checks using tiny, independent examples."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from model import BETA_CAP, PRIORS, infer, prox
from receptive_fields import cosine, estimate


class InferenceTests(unittest.TestCase):
    def test_identity_prox(self):
        x = np.array([[-2., 0., .1, .7, 2.]])
        for prior, expected in [
            ("signed", [-1.9, 0., 0., .6, 1.9]),
            ("nonnegative", [0., 0., 0., .6, 1.9]),
            ("bounded", [0., 0., 0., .6, 1.]),
        ]:
            s, = infer(x, (np.eye(5),), prior, (.1,))
            assert_allclose(s[0], expected)

    def test_beta_threshold_stationarity_and_cap(self):
        v = np.array([-.5, .2, .200001, .9, 1.7, 1e6])
        s = prox(v, .2, "beta")
        assert_allclose(s[:2], 0.)
        assert_allclose((v - s)[2:-1] * (1 - s)[2:-1], .2)
        self.assertEqual(s[-1], BETA_CAP)

    def test_joint_feedback(self):
        # With both codes interior: s1 = x - lambda1 - lambda2, s2 = s1 - lambda2.
        # Independent or sequential inference would give s1 = x - lambda1.
        for prior in ("signed", "nonnegative", "bounded"):
            s1, s2 = infer([[.8]], (np.eye(1), np.eye(1)), prior, (.1, .15))
            assert_allclose(s1, .55, atol=1e-7)
            assert_allclose(s2, .40, atol=1e-7)

    def test_beta_joint_stationarity(self):
        s1, s2 = infer([[.8]], (np.eye(1), np.eye(1)), "beta", (.1, .15))
        assert_allclose(2 * s1 - s2 - .8 + .1 / (1 - s1), 0., atol=1e-7)
        assert_allclose(s2 - s1 + .15 / (1 - s2), 0., atol=1e-7)

    def test_invalid_or_unresolved(self):
        with self.assertRaises(ValueError):
            infer([[1]], (np.eye(1) * 2,), "signed", (.1,))
        with self.assertRaises(ValueError):
            infer([[1]], (np.eye(1), np.eye(2)), "beta", (.1, .1))
        with self.assertRaises(RuntimeError):
            estimate((np.eye(2),), "signed", (.1,), n_probes=16, max_iter=1)


class ReceptiveFieldTests(unittest.TestCase):
    def test_seeded_signed_reverse_correlation(self):
        # A signed identity layer with zero penalty has exactly s=x.
        x = np.random.Generator(np.random.PCG64(0)).normal(size=(38, 4))
        x = x.astype(np.float32).astype(np.float64)
        expected = np.cov(x.T, bias=True)
        a, b = [np.cov(half.T, bias=True) for half in np.split(x, 2)]
        for batch_size in (7, 40):
            (field,), (score,) = estimate((np.eye(4),), "signed", (0.,),
                                          n_probes=38, batch_size=batch_size)
            assert_allclose(field, expected, atol=1e-14)
            assert_allclose(score, cosine(a, b), atol=1e-14)

    def test_joint_shapes_and_silent_units(self):
        d1 = np.eye(2, 3)
        d2 = np.array([[0., 1.], [0., 0.], [1., 0.]])
        for prior in PRIORS:
            fields, scores = estimate((d1, d2), prior, (.01, .1),
                                      n_probes=40, seed=2, batch_size=7)
            self.assertEqual([r.shape for r in fields], [(2, 3), (3, 3)])
            assert_allclose(fields[1][1], 0.)
            self.assertTrue(np.isnan(scores[1][1]))
            self.assertFalse(scores[1][1] >= .90)

    def test_negative_correlation_keeps_its_sign(self):
        assert_allclose(cosine(np.eye(2), -np.eye(2)), [-1., -1.])


if __name__ == "__main__":
    unittest.main()
