"""Fast checks of Section 4 inference and stimulus construction."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from section4 import disk_bank, grating_bank, grating_scores, surrounds
from section4_solver import Solver


class JointTests(unittest.TestCase):
    def test_feedback_and_bounds(self):
        x = np.zeros((2, 256))
        x[1, :4] = [-.8, .011, .8, 1.2]
        # With identity dictionaries, s2 = 0 gives s1 = (x - .001)/2
        # on the positive interior. An active s2 adds its penalty to s1's.
        for prior, lower, upper in [
            ("bounded", [0., .005, .789, 1.], [0., 0., .779, .99]),
            ("nonnegative", [0., .005, .789, 1.189], [0., 0., .779, 1.179]),
            ("signed_l1", [-.789, .005, .789, 1.189], [-.779, 0., .779, 1.179]),
        ]:
            with self.subTest(prior=prior):
                solver = Solver(np.eye(64, 256), np.eye(64), prior)
                a, b = solver.solve(x)
                assert_allclose(a[1, :4], lower, rtol=0, atol=2e-11)
                assert_allclose(b[1, :4], upper, rtol=0, atol=2e-11)
                assert_array_equal(a[0], 0.)
                assert_array_equal(b[0], 0.)

    def test_joint_kkt_from_residuals(self):
        # A nonsymmetric upper dictionary distinguishes atoms in rows vs columns.
        d1 = np.eye(64, 256)
        d2 = np.roll(np.eye(64), 5, axis=1)
        x = np.zeros((3, 256))
        x[:, :64] = np.linspace(-.5, 1.5, 192).reshape(3, 64)
        for prior in ("signed_l1", "bounded", "nonnegative", "beta"):
            with self.subTest(prior=prior):
                solver = Solver(d1, d2, prior)
                a, b = solver.solve(x)
                self.assertLessEqual(solver.max_violation, 2e-11)
                diff = a - b @ d2
                for s, g, lam in [(a, (a @ d1 - x) @ d1.T + diff, .001),
                                  (b, -diff @ d2.T, .01)]:
                    if prior == "signed_l1":
                        self.assertTrue(np.all(np.abs(g[s == 0]) <= lam + 2e-11))
                        assert_allclose(g[s != 0], -lam * np.sign(s[s != 0]),
                                        rtol=0, atol=2e-11)
                    else:
                        cap = {"bounded": 1., "beta": 1. - 1e-6}.get(prior, np.inf)
                        self.assertTrue(np.all((s >= 0) & (s <= cap)))
                        grad = g + (lam / (1. - s) if prior == "beta" else lam)
                        self.assertTrue(np.all(grad[s == 0] >= -2e-11))
                        self.assertTrue(np.all(grad[s == cap] <= 2e-11))
                        assert_allclose(grad[(s > 0) & (s < cap)], 0., atol=2e-11)


class StimulusTests(unittest.TestCase):
    def test_disk_calibration(self):
        bank, labels = disk_bank()
        self.assertEqual(bank.shape, (1537, 16, 16))
        self.assertEqual(len(set(labels)), 1536)
        assert_array_equal(bank[0], .5)
        # Adjacent images form the polarity pairs used to resolve ties.
        assert_allclose(bank[1::2] + bank[2::2], 1.)
        for row, col, radius in [(0, 0, 1.), (8, 7, 1.5), (15, 14, 2.)]:
            i = labels.index((row, col, radius, 1))
            self.assertEqual(labels[i ^ 1], (row, col, radius, -1))
            y, x = np.indices((16, 16))
            disk = np.hypot(y - row, x - col) <= radius
            assert_allclose(bank[i + 1], .5 + .15 * disk)

    def test_complete_and_clipped_surrounds(self):
        y, x = np.indices((16, 16))
        for label, offset in [((7, 9, 1.5, 1), .1), ((0, 1, 2., -1), .2)]:
            row, col, radius, polarity = label
            r = np.hypot(y - row, x - col)
            spot, same, opposite, spread, reverse = surrounds(label, offset)
            assert_allclose(spot, .5 + polarity * offset * (r <= radius))
            for sign, local, diffuse in [(1, same, spread), (-1, opposite, reverse)]:
                ring = (radius < r) & (r <= 3)
                assert_allclose(local - spot, sign * polarity * offset * ring)
                assert_allclose(diffuse[r <= radius], spot[r <= radius])
                assert_allclose(np.ptp(diffuse[r > radius]), 0.)
                self.assertAlmostEqual(diffuse.sum(), local.sum())

    def test_grating_phases_and_contrast(self):
        bank = grating_bank()
        self.assertEqual(bank.shape, (6480, 16, 16))
        assert_allclose(bank.mean((1, 2)), .5, rtol=0, atol=1e-14)
        cal, low, high = np.split(bank - .5, [1296, 3888])
        for group, rms in [(cal, .035), (low, .035), (high, .07)]:
            assert_allclose(np.sqrt((group**2).mean((1, 2))), rms)
        assert_allclose(high, 2 * low, atol=1e-14)
        # First aperture, lowest frequency, horizontal stripes. Test phases
        # are halfway between the original phase and the next 45-degree step.
        y, x = np.indices((16, 16))
        window = np.exp(-((y - 3.75)**2 + (x - 3.75)**2) / (2 * 2.88**2))
        for images, count, start in [(cal, 4, 0.), (low, 8, np.pi/8)]:
            for k in range(count):
                wave = np.cos(.2 * np.pi * (y - 3.75) + start + 2*np.pi*k/count)
                pattern = window * (wave - np.average(wave, weights=window))
                assert_allclose(images[k], .035 * pattern / pattern.std(), atol=1e-14)


class ScoringTests(unittest.TestCase):
    def test_wraparound_and_independent_passes(self):
        # A nonzero blank, a zero-degree phase preference, and a turn at 90°.
        a = np.full((6480, 1), .25)
        a[:4, 0] += [.5, .25, 0, 0]
        test = a[1296:].reshape(2, 27, 12, 8, 1)
        test[:, 0, 0, [7, 0], 0] += [.5, .25]
        test[0, 0, 0, [3, 4], 0] += [.125, .25]  # exactly half the reference
        test[1, 0, 0, [3, 4], 0] += [.25, .25]
        test[:, 0, 6, 5, 0] += [.25, .125]
        low, high = grating_scores(a, np.array([.25]), "native")
        self.assertEqual(low["reference"][0], .375)
        self.assertEqual(low["shifted"][0], .1875)
        self.assertTrue(low["phase"][0] and not low["turn"][0])
        self.assertTrue(high["turn"][0] and not high["phase"][0])
        self.assertFalse(low["both"][0] or high["both"][0])
        self.assertTrue(low["peak_turn"][0])

    def test_signed_cancellation(self):
        raw = np.tile([.5, -.5, -.5, .5], 1620)[:, None]
        for readout, expected in [("native", False), ("magnitude", True), ("positive", True)]:
            low, high = grating_scores(raw, np.zeros(1), readout)
            for row in (low, high):
                self.assertEqual(row["responsive"][0], expected)
                self.assertEqual(np.isnan(row["osi"][0]), not expected)
