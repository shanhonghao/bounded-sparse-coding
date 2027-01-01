"""End-to-end checks on the small reference exports, without any photographs."""
import unittest

import numpy as np

from catalog import load, MODELS
from model import infer
from receptive_fields import cosine, estimate


def objective(x, fit, codes):
    total = 0.
    for s, d, lam in zip(codes, fit.dictionaries, fit.penalties):
        total += .5 * np.sum((x - s @ d)**2)
        total += lam * np.sum(-np.log1p(-s) if fit.prior == "beta" else np.abs(s))
        x = s
    return total


class ReferenceTests(unittest.TestCase):
    def test_first_gaussian_probe(self):
        x = np.random.default_rng(0).normal(size=(1, 256)).astype("f4").astype("f8")
        self.assertEqual(len(MODELS), 16)
        for key in MODELS:
            with self.subTest(key=key):
                fit = load(key)
                for d, r, s in zip(fit.synthesis, fit.fields, fit.cosines):
                    self.assertEqual(d.shape, (len(s), 256))
                    self.assertEqual(r.shape, d.shape)
                    self.assertTrue(np.isfinite(r).all())
                codes = infer(x, fit.dictionaries, fit.prior, fit.penalties)
                self.assertAlmostEqual(objective(x, fit, codes),
                                       objective(x, fit, fit.first_codes), delta=1e-6)

    def test_figure_6(self):
        fit = load("joint-bounded-64-256")
        self.assertEqual(fit.epoch, 26613)
        self.assertEqual([sum(s >= .90) for s in fit.cosines], [64, 247])
        np.testing.assert_allclose(fit.synthesis[1], fit.dictionaries[1] @ fit.dictionaries[0])

    def test_short_estimate(self):
        fit = load("single-bounded-64-0.001")
        fields, _ = estimate(fit.dictionaries, fit.prior, fit.penalties, n_probes=4096)
        self.assertGreater(np.median(cosine(fields[0], fit.fields[0])), .94)
