"""Synthetic checks for the Appendix B.1 CPU reference."""

import unittest

import numpy as np

from model import PRIORS, prox
from train import _code_batch, _initialize, _plateau, _update_dictionary, fit


class TrainingTests(unittest.TestCase):
    def test_gaussian_start(self):
        first, second = _initialize(7, (4, 8), 0)
        np.testing.assert_array_equal(first, _initialize(7, (4,), 0)[0])
        for i, d in enumerate((first, second), 1):
            rng = np.random.default_rng(np.random.SeedSequence(0, spawn_key=(1, i)))
            raw = rng.standard_normal(d.shape, dtype=np.float32)
            expected = raw / np.maximum(1, np.linalg.norm(raw, axis=1, keepdims=True))
            np.testing.assert_allclose(d, expected, atol=1e-7)

    def test_joint_coordinates_match_dense_stacked_system(self):
        # A separate, dense reference recalculates every gradient from scratch.
        rng = np.random.default_rng(58)
        x = rng.normal(size=(5, 5))
        a, b = _initialize(5, (3, 4), 4)
        ds = (a.astype(float), b.astype(float))
        matrix = np.block([[a.T, np.zeros((5, 4))], [-np.eye(3), b.T]])
        targets = np.column_stack((x, np.zeros((5, 3))))
        for prior in PRIORS:
            packed = rng.uniform(0, 0.4, (5, 7))
            codes = [packed[:, :3].copy(), packed[:, 3:].copy()]
            _code_batch(x, codes, ds, prior, (0.05, 0.1), passes=4)
            for _ in range(4):
                for block, lam in [(slice(0, 3), 0.05), (slice(3, 7), 0.1)]:
                    atoms = matrix[:, block]
                    gradient = (packed @ matrix.T - targets) @ atoms
                    q = np.sum(atoms**2, axis=0)
                    sub = packed[:, block]
                    possible = prox(sub - gradient / q, lam / q, prior)
                    ids = np.arange(len(x)), np.argmax(np.abs(possible - sub), axis=1)
                    sub[ids] = possible[ids]
            np.testing.assert_allclose(np.hstack(codes), packed, atol=1e-10)

    def test_atom_guard_and_projection(self):
        d = np.eye(2, dtype=np.float32)
        x = np.array([[0, 4], [0, 4]], dtype=np.float32)
        s = np.array([[1, 0], [1, 0]], dtype=np.float32)
        _update_dictionary(d, s.T @ s, s.T @ x, len(x), 2)
        np.testing.assert_array_equal(d, [[0, 1], [0, 1]])

    def test_fixed_budget_training(self):
        x = np.random.default_rng(13).standard_normal((13, 8), dtype=np.float32)
        for widths in [(4,), (4, 6)]:
            for prior in PRIORS:
                with self.subTest(widths=widths, prior=prior):
                    records = []
                    ds, history = fit(x, widths, prior, (0.01,) * len(widths),
                                      max_epochs=4, batch_size=5, callback=records.append)
                    self.assertEqual(history, records)
                    self.assertEqual(history[-1]["epoch"], 4)
                    self.assertFalse(history[-1]["plateau"])
                    self.assertTrue(np.all(np.diff([r["objective"] for r in history]) < 0))
                    for d in ds:
                        self.assertEqual(d.dtype, np.float32)
                        self.assertLessEqual(np.max(np.linalg.norm(d, axis=1)), 1 + 1e-6)

    def test_plateau_uses_every_layer(self):
        fixed = dict(objective=2, reconstruction=1, nonzero_fractions=(0.4, 0.5))
        self.assertFalse(_plateau([fixed] * 999))
        self.assertTrue(_plateau([fixed] * 1000))
        changing = [dict(fixed, nonzero_fractions=(0.4, i / 1000)) for i in range(1000)]
        self.assertFalse(_plateau(changing))

    def test_reject_invalid_settings(self):
        x = np.zeros((2, 3))
        for kw in ({"passes": 0}, {"max_epochs": -1}, {"batch_size": 0}, {"seed": -1}):
            with self.assertRaises(ValueError):
                fit(x, (2,), "bounded", (0.01,), **kw)
        with self.assertRaises(ValueError):
            fit(x, (2, 3), "beta", (0.01,), max_epochs=1)


if __name__ == "__main__":
    unittest.main()
