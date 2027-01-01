"""Small NumPy implementation of the learning procedure in Appendix B.1.

Samples and atoms are rows. Training has a fixed code budget per epoch.
Use fresh inference with the dictionaries held fixed for response measurements.
"""

import numpy as np

from model import PRIORS, prox


def _stream(seed, kind, index):
    sequence = np.random.SeedSequence(seed, spawn_key=(kind, index))
    return np.random.Generator(np.random.PCG64(sequence))


def _initialize(input_size, widths, seed):
    """One independent Gaussian draw per layer, projected onto the unit ball."""
    dictionaries = []
    for layer, width in enumerate(widths, start=1):
        d = _stream(seed, 1, layer).standard_normal((width, input_size), dtype=np.float32)
        d /= np.maximum(1, np.sqrt((d * d).sum(axis=1, keepdims=True)))
        dictionaries.append(d)
        input_size = width
    return tuple(dictionaries)


def _code_batch(x, codes, dictionaries, prior, penalties, passes):
    """Update the warm codes in place. Each sample chooses its own coordinate."""
    rows = np.arange(len(x))
    grams = [d @ d.T for d in dictionaries]
    if len(grams) == 2:
        # The lower code is also the target of the second reconstruction.
        grams[0] += np.eye(len(grams[0]), dtype=x.dtype)

    for step in range(passes):
        # Refresh the gradients periodically to limit accumulated roundoff.
        if step % 32 == 0:
            gradients = []
            for i, (s, d) in enumerate(zip(codes, dictionaries)):
                target = x if i == 0 else codes[0]
                residual = s @ d - target
                gradients.append(residual @ d.T)
                if i == 1:
                    gradients[0] -= residual

        for i, (s, gram, lam) in enumerate(zip(codes, grams, penalties)):
            # Exact conditional minimum at each coordinate, then take only
            # the largest absolute change. Ties go to the first unit.
            q = np.diag(gram)
            safe = np.where(q > 0, q, 1)
            candidate = prox(s - gradients[i] / safe, lam / safe, prior)
            candidate[:, q == 0] = 0
            unit = np.argmax(np.abs(candidate - s), axis=1)
            updated = candidate[rows, unit]
            delta = (updated - s[rows, unit])[:, None]
            s[rows, unit] = updated

            # Update both gradients immediately, including the cross term.
            gradients[i] += delta * gram[unit]
            if len(codes) == 2:
                cross = dictionaries[1].T if i == 0 else dictionaries[1]
                gradients[1 - i] -= delta * cross[unit]


def _update_dictionary(d, gram, cross, count, sweeps):
    """Cyclic conditional least squares, using sums over the entire epoch."""
    guarded = np.diag(gram) / count < 1e-8
    for _ in range(sweeps):
        for j in range(len(d)):
            if guarded[j]:
                continue
            # Remove all other atoms from the target, then project the fit.
            u = cross[j] - gram[j] @ d + gram[j, j] * d[j]
            d[j] = u / max(gram[j, j], np.linalg.norm(u))
    if not np.isfinite(d).all() or np.max(np.linalg.norm(d, axis=1)) > 1 + 1e-6:
        raise FloatingPointError("Invalid dictionary after update")


def _plateau(history):
    """Check all least-squares slopes, including each layer's active fraction."""
    if len(history) < 1000:
        return False
    values = np.array([[h["objective"], h["reconstruction"], *h["nonzero_fractions"]]
                       for h in history[-1000:]], dtype=np.float64)
    t = np.arange(1000) - 499.5
    slopes = t @ (values - values.mean(axis=0)) / (t @ t)
    return bool(np.all(np.abs(slopes) <= 1e-8))


def fit(x, widths, prior, penalties, *, seed=0, max_epochs=40_000, passes=100,
        sweeps=10, batch_size=50_000, callback=None):
    """Return (tuple of learned dictionaries, list of epoch records).

    Supply preprocessed rows, e.g. the centered training patches for Figures
    2–6. No additional centering is applied. Use (64,) and (0.001,) for one
    layer or (64, 256) and (0.001, 0.01) for two layers. Both use the same prior.
    The default budget is for the full study and is expensive on a CPU.
    For a small example, use a subset of rows and set max_epochs explicitly.

    The optional callback receives a copy of each epoch record. A plateau
    describes training metrics only. Floating-point differences can change
    both the fitted atoms and the stopping epoch across implementations.
    """
    x = np.asarray(x, dtype=np.float32)
    widths, penalties = tuple(widths), tuple(penalties)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("Provide a nonempty finite matrix with samples in rows")
    if prior not in PRIORS or len(widths) not in (1, 2) or len(widths) != len(penalties):
        raise ValueError("Use one supported prior and one penalty per layer (one or two layers)")
    if any(type(k) is not int or k <= 0 for k in (*widths, max_epochs, passes, sweeps, batch_size)):
        raise ValueError("Widths and training budgets must be positive integers")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Use an unsigned 32-bit seed")
    if any(not np.isfinite(lam) or not 0 <= lam <= np.finfo(np.float32).max for lam in penalties):
        raise ValueError("Use finite, nonnegative float32 penalties")

    n = len(x)
    dictionaries = _initialize(x.shape[1], widths, seed)
    warm = [np.zeros((n, k), np.float32) for k in widths]
    history = []
    for epoch in range(1, max_epochs + 1):
        order = _stream(seed, 2, epoch).permutation(n)
        grams = [np.zeros((k, k), np.float32) for k in widths]
        crosses = [np.zeros_like(d) for d in dictionaries]
        target_squares = np.zeros(len(widths), np.float32)
        cost = 0.0
        for start in range(0, n, batch_size):
            ids = order[start:start + batch_size]
            batch = x[ids]
            codes = [bank[ids] for bank in warm]
            _code_batch(batch, codes, dictionaries, prior, penalties, passes)
            for i, (s, lam) in enumerate(zip(codes, penalties)):
                warm[i][ids] = s
                target = batch if i == 0 else codes[0]
                grams[i] += s.T @ s
                crosses[i] += s.T @ target
                target_squares[i] += np.sum(target * target)
                values = s.astype(np.float64)
                penalty = -np.log1p(-values) if prior == "beta" else np.abs(values)
                cost += float(lam) * penalty.sum()

        # Hold the inferred codes fixed throughout this dictionary update.
        reconstruction = 0.0
        for d, gram, cross, norm2 in zip(dictionaries, grams, crosses, target_squares):
            _update_dictionary(d, gram, cross, n, sweeps)
            # Half squared residual from the same full-epoch statistics.
            w = d.astype(np.float64)
            reconstruction += 0.5 * (norm2 + np.sum((gram @ w - 2 * cross) * w)) / n
        objective = reconstruction + cost / n
        if not np.isfinite(objective):
            raise FloatingPointError(f"Nonfinite training objective at epoch {epoch}")
        record = dict(epoch=epoch, objective=float(objective),
                      reconstruction=float(reconstruction),
                      nonzero_fractions=tuple(np.count_nonzero(s) / s.size for s in warm))
        history.append(record)
        record["plateau"] = _plateau(history)
        if callback is not None:
            callback(record.copy())
        if record["plateau"]:
            break
    return dictionaries, history
