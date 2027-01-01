"""Measure both layers' input sensitivities using the same Gaussian probes."""
import numpy as np

from model import Solver


def cosine(a, b):
    """Signed row cosines. Undefined (zero-norm) pairs fail the >= 0.90 test."""
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(axis=1), denom,
                     out=np.full(len(a), np.nan), where=denom > 0)


def estimate(dictionaries, prior, penalties, *, n_probes=1024, seed=0,
             batch_size=256, max_iter=250_000):
    """Return (fields, split_half_cosines), each a tuple in layer order.

    Each field matrix has shape (units, pixels). Default to a small, noisy
    demonstration. The reference maps used n_probes=1_000_000, seed=0.
    """
    if n_probes < 4 or n_probes % 2 or batch_size < 1:
        raise ValueError("Use an even n_probes >= 4 and a positive batch_size")
    solver = Solver(dictionaries, prior, penalties)
    rng = np.random.Generator(np.random.PCG64(seed))
    pixels, units = solver.first.shape[1], len(solver.penalty)
    half = n_probes // 2

    def moments():
        # Accumulate signed responses and raw cross-products in double precision.
        sum_x, sum_s = np.zeros(pixels), np.zeros(units)
        cross = np.zeros((units, pixels))
        for start in range(0, half, batch_size):
            size = min(batch_size, half - start)
            # Keep each patch's mean, with no clipping, offsets or whitening.
            x = rng.normal(size=(size, pixels)).astype(np.float32).astype(np.float64)
            s = np.hstack(solver.solve(x, max_iter=max_iter))
            if solver.cuts:  # Published joint maps used float32 response exports.
                s = s.astype(np.float32).astype(np.float64)
            sum_x += x.sum(axis=0)
            sum_s += s.sum(axis=0)
            cross += s.T @ x
        return sum_x / half, sum_s / half, cross / half

    # The denominator d² is 1. Subtract the mean across trials for each pixel
    # and each unit, including for the pooled estimate (not a mean of two RFs).
    x1, s1, cross1 = moments()
    x2, s2, cross2 = moments()
    r1 = cross1 - np.outer(s1, x1)
    r2 = cross2 - np.outer(s2, x2)
    fields = (cross1 + cross2) / 2 - np.outer((s1 + s2) / 2, (x1 + x2) / 2)
    scores = cosine(r1, r2)
    return tuple(np.split(fields, solver.cuts)), tuple(np.split(scores, solver.cuts))
