"""Joint inference for the fixed Section 4 dictionaries (Appendices A.3 and B).

Rows of D1 and D2 are atoms. Each input row has already undergone the desired
mean treatment. Use the original layer penalties and double precision throughout.
"""
import numpy as np


class Solver:
    """Zero-start FISTA, restricted solves, then a check on every coordinate."""

    def __init__(self, d1, d2, prior):
        if prior not in ("bounded", "nonnegative", "beta", "signed_l1"):
            raise ValueError(f"Unknown rule: {prior}")
        self.prior = prior
        self.signed = prior == "signed_l1"
        self.beta = prior == "beta"
        self.cap = {"bounded": 1., "beta": 1. - 1e-6}.get(prior, np.inf)
        self.d1, self.d2 = (np.asarray(d, dtype=np.float64) for d in (d1, d2))
        if self.d1.shape != (64, 256) or self.d2.ndim != 2 or self.d2.shape[1] != 64:
            raise ValueError("Expected 64 by 256 and m by 64 dictionaries")
        for d in (self.d1, self.d2):
            if not d.size or not np.isfinite(d).all() or np.any(np.linalg.norm(d, axis=1) > 1 + 1e-6):
                raise ValueError("Invalid dictionary or atom outside the unit ball")
        m = len(self.d2)
        self.lam = np.repeat([0.001, 0.01], [64, m])
        # The stacked squared error is ||s @ design - (x,0)||² / 2.
        self.design = np.block([[self.d1, -np.eye(64)], [np.zeros((m, 256)), self.d2]])
        self.h = self.design @ self.design.T
        self.lower_gram = self.d1 @ self.d1.T
        self.step = 1 / np.linalg.eigvalsh(self.h)[-1]
        self.eta = 1 / max(1., np.linalg.norm(self.h, ord=np.inf))
        self.max_violation = 0.

    def _update(self, y, b, step):
        # Compute y @ H - b without forming the wide upper-layer product.
        lower = y[:, :64]
        upper_error = y[:, 64:] @ self.d2 - lower
        grad = np.empty_like(y)
        grad[:, :64] = lower @ self.lower_gram - upper_error - b[:, :64]
        grad[:, 64:] = upper_error @ self.d2.T
        v = y - step * grad
        cost = step * self.lam
        if self.signed:
            return np.copysign(np.maximum(np.abs(v) - cost, 0.), v)
        if self.beta:
            u = np.maximum(v, cost)
            root = np.sqrt((1. - u)**2 + 4 * cost)
            return np.minimum(2 * (u - cost) / (1. + u + root), self.cap)
        return np.clip(v - cost, 0., self.cap)

    def _fista(self, b):
        active = np.arange(len(b))
        scale = np.maximum(1., np.abs(b).max(axis=1))
        out = np.empty_like(b)
        s = y = np.zeros_like(b)
        t = np.ones((len(b), 1))
        for iteration in range(1, 50001):
            new = self._update(y, b, self.step)
            delta = new - s
            # Adaptive restart independently for each stimulus.
            next_t = (1. + np.sqrt(1. + 4 * t**2)) / 2
            restart = np.einsum("ij,ij->i", y - new, delta) > 0
            next_t[restart] = 1.
            momentum = (t - 1.) / next_t
            momentum[restart] = 0.
            y = new + momentum * delta
            s, t = new, next_t
            if iteration % 20 == 0:
                # Normalized proximal-gradient residual in Eq. B.1.
                check = self._update(s, b, self.eta)
                residual = np.max(np.abs(s - check), axis=1) / (self.eta * scale)
                done = (residual <= 1e-5) & (np.max(np.abs(delta), axis=1) < 1e-7)
                if done.any():
                    out[active[done]] = s[done]
                    if done.all():
                        return out
                    active, scale, b, s, t, y = (a[~done] for a in (active, scale, b, s, t, y))
        raise RuntimeError(f"FISTA failed its checks on {len(active)} stimuli")

    def _violation(self, s, g):
        """Signed violation of the KKT conditions, given the smooth gradient g."""
        if self.signed:
            return np.where(s == 0., np.maximum(np.abs(g) - self.lam, 0.),
                            g + np.sign(s) * self.lam)
        v = g + (self.lam / (1. - s) if self.beta else self.lam)
        return np.where(s == 0., np.minimum(v, 0.),
                        np.where(s == self.cap, np.maximum(v, 0.), v))

    def _linear_step(self, ix, matrix, rhs, s, signs):
        """Minimize the quadratic on a face, or descend to a boundary if singular."""
        if np.count_nonzero(ix >= 64) <= 64:
            try:
                return np.linalg.solve(matrix, rhs) - s, 1.
            except np.linalg.LinAlgError:
                pass
        # Rank from the original design, without a ridge penalty.
        a = self.design[ix]
        u, singular, _ = np.linalg.svd(a, full_matrices=len(ix) > a.shape[1])
        rank = np.sum(singular > max(a.shape) * singular[0] * np.finfo(float).eps)
        if rank == len(ix):
            return u @ ((u.T @ rhs) / singular**2) - s, 1.
        null = u[:, rank:]
        step = null @ (null.T @ rhs)
        if np.max(np.abs(step)) <= 1e-13:
            step = null[:, 0].copy()
            if not np.any(step * signs < 0.):
                step *= -1.
        return step / np.max(np.abs(step)), np.inf

    def _refine(self, s, b):
        """Stay on the current face until stationary or a boundary is reached."""
        free = (s != 0.) & (s != self.cap)
        signs = np.sign(s) if self.signed else np.ones_like(s)
        for _ in range(2048):
            ix = np.flatnonzero(free)
            if len(ix):
                block = self.h[np.ix_(ix, ix)]
                base = s[ix]
                if self.beta:
                    # Newton step, including curvature of the log barrier.
                    block.flat[::len(ix)+1] += self.lam[ix] / (1. - base)**2
                    rhs = b[ix] - self.h[ix] @ s - self.lam[ix] / (1. - base)
                    step, limit = np.linalg.solve(block, rhs), 1.
                else:
                    rhs = b[ix] - self.lam[ix] * signs[ix]
                    if self.cap == 1.:
                        pinned = np.flatnonzero((s == 1.) & ~free)
                        rhs -= self.h[np.ix_(ix, pinned)].sum(axis=1)
                    step, limit = self._linear_step(ix, block, rhs, base, signs[ix])
                # A signed coordinate must pass through zero before changing sign.
                distance = np.full(len(ix), np.inf)
                with np.errstate(over="ignore"):  # A very distant bound may give infinity.
                    np.divide(-base, step, out=distance, where=step * signs[ix] < 0)
                    if np.isfinite(self.cap):
                        np.divide(self.cap - base, step, out=distance, where=step > 0)
                j = np.argmin(distance)
                if distance[j] <= limit:
                    if not np.isfinite(distance[j]):
                        raise ArithmeticError("No feasible boundary on a singular face")
                    trial = base + distance[j] * step
                    s[ix] = signs[ix] * np.clip(signs[ix] * trial, 0., self.cap)
                    s[ix[j]] = self.cap if not self.signed and step[j] > 0 else 0.
                    free[ix[j]] = False
                    continue
                s[ix] = base + step
            g = self.h @ s - b
            error = np.abs(self._violation(s, g))
            if error.max() <= 1e-11:
                return
            if np.max(error[free], initial=0.) <= 1e-11:
                j = np.argmax(error)
                free[j] = True
                if self.signed:
                    signs[j] = -np.sign(g[j])
        raise ArithmeticError("Active-set refinement failed its optimality check")

    def solve(self, x):
        """Return two matrices of activities. max_violation tracks all calls."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or not len(x) or x.shape[1] != 256 or not np.isfinite(x).all():
            raise ValueError("Expected finite input rows of length 256")
        result = np.empty((len(x), len(self.lam)))
        for start in range(0, len(x), 512):
            rows = x[start:start + 512]
            b = np.zeros((len(rows), len(self.lam)))
            b[:, :64] = rows @ self.d1.T
            s = self._fista(b)
            for code, drive in zip(s, b):
                self._refine(code, drive)
            # Recompute the gradients from both residuals, independently of H.
            residual = s @ self.design
            residual[:, :256] -= rows
            peak = np.max(np.abs(self._violation(s, residual @ self.design.T)))
            if not np.isfinite(peak) or peak > 2e-11:
                raise ArithmeticError(f"Maximum stationarity violation {peak:.3g}")
            if not self.signed and (s.min() < 0. or s.max() > self.cap):
                raise ArithmeticError("Activity outside the allowed range")
            self.max_violation = max(self.max_violation, float(peak))
            result[start:start + len(rows)] = s
        return result[:, :64], result[:, 64:]
