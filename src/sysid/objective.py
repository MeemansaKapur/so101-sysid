"""Output-error objective on multiple-shooting windows.

    J(x) = sum_windows sum_t sum_j ((q_sim_j(t; x) - q_meas_j(t)) / sigma_j)^2 + lam * ||x - x_prior||^2

with x the normalised (log) parameter vector. Residuals are whitened by the measurement
noise sigma_j, so lam has a Bayesian reading: lam = 1 is a Gaussian prior with standard
deviation 1 in log space (a factor e ~ 2.7 about nominal).
Dropped reads (NaN) contribute zero residual; the vector length never changes.
"""

from __future__ import annotations

import numpy as np

from .data import Trajectory
from .params import ParamSpace
from .rollout import WindowedProblem
from .truth_sim import TICK


def estimate_noise_sigma(trajs: list[Trajectory], min_hold: int = 40, settle: int = 25) -> np.ndarray:
    """Per-joint measurement noise from truly static segments: *all* arm commands constant for
    >= min_hold samples, skipping the first ``settle`` samples, with a linear trend removed (slow sag).
    Requiring every joint to be still matters: if only joint j is held while others move, coupling
    shakes joint j through its gear play and the 'noise' estimate absorbs that motion (measured:
    4-7x the true sensor noise). Floored at the quantisation std TICK/sqrt(12)."""
    vals: list[list[float]] = [[] for _ in range(5)]
    for tr in trajs:
        moving = np.concatenate([[True], (np.abs(np.diff(tr.u, axis=0)) > 1e-9).any(1)])
        change = np.concatenate([np.where(moving)[0], [tr.n]])
        for a, b in zip(change[:-1], change[1:]):
            if b - a < min_hold:
                continue
            for j in range(5):
                seg = tr.q[a + settle:b, j]
                k = np.isfinite(seg)
                if k.sum() > 5:
                    tt = np.arange(len(seg))[k]
                    resid = seg[k] - np.polyval(np.polyfit(tt, seg[k], 1), tt)
                    vals[j].append(np.mean(resid**2))
    floor = TICK / np.sqrt(12)
    return np.array([max(np.sqrt(np.median(v)) if v else floor, floor) for v in vals])


class Objective:
    def __init__(self, problem: WindowedProblem, space: ParamSpace, sigma: np.ndarray, lam: float = 1.0,
                 x_prior: np.ndarray | None = None, fd_step: float = 1e-2, sample_weights: np.ndarray | None = None,
                 joint_weights: np.ndarray | None = None):
        self.prob = problem
        self.space = space
        self.sigma = np.asarray(sigma, float)
        self.jw = np.ones(5) if joint_weights is None else np.asarray(joint_weights, float)
        self.lam = float(lam)
        self.x_prior = np.zeros(space.n) if x_prior is None else np.asarray(x_prior, float)
        self.fd_step = fd_step
        self.y = np.where(problem.mask, problem.y, 0.0)
        self.mask = problem.mask
        # optional per-sample weights (bootstrap replicates reweight whole windows)
        self.sw = None if sample_weights is None else np.sqrt(np.asarray(sample_weights, float))[:, None]
        self.n_data = int((problem.mask & (self.jw > 0)[None]).sum())
        self.nfev = 0

    # ------------------------------------------------------------------ residuals
    def _data_res(self, pred: np.ndarray) -> np.ndarray:
        r = np.where(self.mask, (pred - self.y) * (self.jw / self.sigma), 0.0)
        if self.sw is not None:
            r = r * self.sw
        return r.ravel()

    def _prior_res(self, x: np.ndarray) -> np.ndarray:
        return np.sqrt(self.lam) * (x - self.x_prior) if self.lam > 0 else np.zeros(0)

    def residuals(self, x: np.ndarray) -> np.ndarray:
        self.nfev += 1
        pred = self.prob.predict(self.space.from_x(x))
        return np.concatenate([self._data_res(pred), self._prior_res(x)])

    def residuals_many(self, X: np.ndarray) -> list[np.ndarray]:
        self.nfev += len(X)
        preds = self.prob.predict_many([self.space.from_x(x) for x in X])
        return [np.concatenate([self._data_res(p), self._prior_res(x)]) for p, x in zip(preds, X)]

    def cost(self, x: np.ndarray) -> float:
        r = self.residuals(x)
        return 0.5 * float(r @ r)

    # ------------------------------------------------------------------ Jacobian
    def jacobian(self, x: np.ndarray, central: bool = False, r0: np.ndarray | None = None) -> np.ndarray:
        """Finite-difference Jacobian of the full residual vector w.r.t. x; all perturbed
        parameter sets are rolled out in one batched call."""
        h = self.fd_step
        n = self.space.n
        lo, hi = self.space.bounds()
        steps = np.where(x + h <= hi, h, -h)  # step inward at an upper bound
        if central:
            Xp = x[None] + np.diag(steps)
            Xm = x[None] - np.diag(steps)
            res = self.residuals_many(np.vstack([Xp, Xm]))
            J = np.stack([(res[i] - res[n + i]) / (2 * steps[i]) for i in range(n)], axis=1)
        else:
            if r0 is None:
                r0 = self.residuals(x)
            res = self.residuals_many(x[None] + np.diag(steps))
            J = np.stack([(res[i] - r0) / steps[i] for i in range(n)], axis=1)
        return J

    def data_rows(self) -> slice:
        return slice(0, self.y.size)
