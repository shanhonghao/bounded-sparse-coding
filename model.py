"""Activity costs and joint inference. Examples are rows, as are dictionary atoms."""
import numpy as np

PRIORS = ("signed", "nonnegative", "bounded", "beta")
BETA_CAP = 1 - 1e-6


def prox(v, strength, prior):
    """Minimize 0.5*(s-v)^2 + strength*cost(s) for each coefficient."""
    if prior == "signed":
        return np.sign(v) * np.maximum(np.abs(v) - strength, 0)
    if prior == "nonnegative":
        return np.maximum(v - strength, 0)
    if prior == "bounded":
        return np.clip(v - strength, 0, 1)
    if prior == "beta":
        # Below threshold s=0. Otherwise solve (v-s)(1-s)=strength.
        # Rationalizing the smaller root avoids cancellation near threshold.
        u = np.maximum(v, strength)
        root = np.sqrt((u - 1)**2 + 4 * strength)
        return np.minimum(2 * (u - strength) / (1 + u + root), BETA_CAP)
    raise ValueError(f"Choose a prior from {PRIORS}")


class Solver:
    """Cache the quadratic part of the fixed-dictionary problem across batches.

    The companion uses double-precision FISTA for both depths. The paper used
    splitting and refinement for the centered single layers. The same convex
    objective can admit multiple optimal codes, so compare objectives as well.
    """

    def __init__(self, dictionaries, prior, penalties):
        if prior not in PRIORS:
            raise ValueError(f"Choose a prior from {PRIORS}")
        self.prior = prior
        layers = tuple(np.asarray(d, dtype=np.float64) for d in dictionaries)
        if len(layers) not in (1, 2):
            raise ValueError("Expected one or two row dictionaries")
        for d in layers:
            if d.ndim != 2 or not d.size or not np.isfinite(d).all():
                raise ValueError("Each dictionary must be a nonempty finite matrix")
            if np.any(np.linalg.norm(d, axis=1) > 1 + 1e-6):
                raise ValueError("Each atom must lie in the unit ball")
        lam = np.asarray(penalties, dtype=np.float64)
        if lam.shape != (len(layers),) or not np.isfinite(lam).all() or np.any(lam < 0):
            raise ValueError("Provide one finite nonnegative penalty per layer")
        self.penalty = np.repeat(lam, [len(d) for d in layers])
        self.first = layers[0]
        self.cuts = [len(self.first)] if len(layers) == 2 else []

        # Stack the activities so the smooth gradient is s @ H - b.
        # The second residual s1 - s2 @ D2 couples both layers in BOTH directions.
        h = self.first @ self.first.T
        if len(layers) == 2:
            second = layers[1]
            if second.shape[1] != len(self.first):
                raise ValueError("Each upper atom must have one entry per lower unit")
            h = np.block([[h + np.eye(len(self.first)), -second.T],
                          [-second, second @ second.T]])
        self.h = h
        self.step = 1 / max(1.0, np.linalg.eigvalsh(h)[-1])
        self.eta = 1 / max(1.0, np.linalg.norm(h, ord=np.inf))  # Appendix B.2

    def solve(self, x, *, max_iter=250_000):
        """Start from zero. Stop each row only after both Appendix B.2 FISTA checks."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or not x.size or x.shape[1] != self.first.shape[1]:
            raise ValueError("Expected a nonempty (examples, pixels) matrix")
        if not np.isfinite(x).all() or max_iter < 1:
            raise ValueError("Use finite inputs and a positive iteration limit")

        b = np.zeros((len(x), len(self.penalty)))
        b[:, :len(self.first)] = x @ self.first.T
        scale = np.maximum(max(1., self.penalty.max()), np.abs(b).max(axis=1))
        answer = np.empty_like(b)
        active = np.arange(len(x))
        s = y = np.zeros_like(b)
        t = np.ones((len(x), 1))
        for i in range(1, max_iter + 1):
            new = prox(y - self.step * (y @ self.h - b),
                       self.step * self.penalty, self.prior)
            delta = new - s
            # Restart acceleration for a row if its momentum points uphill.
            next_t = (1 + np.sqrt(1 + 4 * t**2)) / 2
            restart = np.sum((y - new) * delta, axis=1) > 0
            next_t[restart] = 1.
            y = new + ((t - 1) / next_t) * delta
            y[restart] = new[restart]
            s, t = new, next_t

            # Retire solved rows in blocks so rare hard probes do not hold up a batch.
            if i % 20 == 0 or i == max_iter:
                if not np.isfinite(s).all():
                    raise FloatingPointError("Nonfinite activity during inference")
                check = prox(s - self.eta * (s @ self.h - b),
                             self.eta * self.penalty, self.prior)
                residual = np.max(np.abs(s - check), axis=1) / (self.eta * scale)
                done = (residual <= 1e-5) & (np.max(np.abs(delta), axis=1) < 1e-7)
                if done.any():
                    answer[active[done]] = s[done]
                    if done.all():
                        return tuple(np.split(answer, self.cuts, axis=1))
                    active, b, scale, s, t, y = (
                        a[~done] for a in (active, b, scale, s, t, y)
                    )
        raise RuntimeError(f"{len(active)} rows failed inference after {max_iter} steps. "
                           "Increase max_iter before estimating fields.")


def infer(x, dictionaries, prior, penalties, *, max_iter=250_000):
    """Return one (examples, units) activity matrix per layer."""
    return Solver(dictionaries, prior, penalties).solve(x, max_iter=max_iter)
