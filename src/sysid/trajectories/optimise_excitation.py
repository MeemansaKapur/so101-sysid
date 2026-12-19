"""Optimal excitation design (context §7.2).

Choose the Fourier coefficients of a multi-joint trajectory to minimise the condition number of
the sensitivity matrix S = d q_sim / d log(theta), computed by finite differences on the nominal
model, subject to amplitude/velocity limits (enforced by rescaling inside ``fourier_from_coeffs``)
and collision-free motion (rejection by the safety simulator). CMA-ES, because the criterion is
non-smooth in the coefficients.

The criterion uses the parameters that the identifiability analysis says are determinable in
principle (kp, damping, armature, tau_max, delay); Coulomb friction is left out because on this
servo its columns are near zero for any excitation, which would make every design look equally bad.
"""

from __future__ import annotations

import time

import numpy as np

from ..data import Trajectory
from ..model import Kinematics
from ..params import ParamSpace, joint_param_names, nominal_params
from ..rollout import WindowedProblem
from .generators import CENTER, DEG, FOURIER_AMP_DEG, PERIOD, fourier_from_coeffs, hold

CRIT_KINDS = ("kp", "damping", "armature", "tau_max")


def _spec_from_coeffs(c: np.ndarray, periods: int, f0: float, vmax_deg: float = 150.0) -> np.ndarray:
    u = fourier_from_coeffs(c, f0, periods)
    dev = u - CENTER
    s = np.min(FOURIER_AMP_DEG * DEG / np.maximum(np.abs(dev).max(0), 1e-9))
    u = CENTER + dev * s
    v = np.abs(np.diff(u, axis=0)).max() / PERIOD
    if v > vmax_deg * DEG:
        u = CENTER + (u - CENTER) * (vmax_deg * DEG / v)
    return np.vstack([hold(CENTER, 0.5), u, hold(CENTER, 0.5)])


def sensitivity(u: np.ndarray, h: float = 1e-2, window_s: float = 1.5) -> tuple[np.ndarray, list[str]]:
    """Normalised sensitivity matrix of the noise-free nominal response to log-parameters."""
    nom = nominal_params()
    nom.delay_s = 0.015
    t = np.arange(len(u)) * PERIOD
    tr = Trajectory("design", "fourier", t, u, u.copy())
    # noise-free reference response becomes the 'measurement' (only its shape matters for S)
    prob = WindowedProblem([tr], window_s=window_s)
    names = joint_param_names(CRIT_KINDS) + ["delay_s"]
    space = ParamSpace(names, nominal_params(), fixed=nom)
    x0 = space.to_x(nom)
    X = np.vstack([x0] + [x0 + h * np.eye(len(names))[i] for i in range(len(names))])
    preds = prob.predict_many([space.from_x(x) for x in X])
    S = np.stack([(preds[i + 1] - preds[0]).ravel() / h for i in range(len(names))], 1)
    return S / np.deg2rad(0.05), names  # in units of a 0.05 deg noise floor


def criterion(S: np.ndarray) -> float:
    sv = np.linalg.svd(S, compute_uv=False)
    return float(np.log10(sv.max() / max(sv.min(), 1e-300)))


def ee_ok(u: np.ndarray, min_z: float = 0.05) -> bool:
    kin = Kinematics()
    return bool(kin.fk(u[::10])[:, 2].min() > min_z)


def optimise(nh: int = 3, periods: int = 2, f0: float = 0.15, evals: int = 240, seed: int = 0, log=print) -> dict:
    import cma

    rng = np.random.default_rng(seed)
    c0 = rng.normal(size=(5, nh, 2)).ravel() * 0.5
    es = cma.CMAEvolutionStrategy(list(c0), 0.5, {"seed": seed + 1, "maxfevals": evals, "verbose": -9})
    best = (np.inf, None)
    t0 = time.time()
    hist = []
    while not es.stop():
        X = es.ask()
        f = []
        for x in X:
            u = _spec_from_coeffs(np.asarray(x).reshape(5, nh, 2), periods, f0)
            if not ee_ok(u):
                f.append(99.0)
                continue
            val = criterion(sensitivity(u)[0])
            f.append(val)
            if val < best[0]:
                best = (val, np.asarray(x).copy())
        es.tell(X, f)
        hist.append(min(f))
        log(f"[excite] gen {len(hist):3d} best log10 cond {best[0]:.3f}")
    return {"coeffs": best[1].reshape(5, nh, 2), "log10_cond": best[0], "history": hist,
            "seconds": time.time() - t0, "nh": nh, "periods": periods, "f0": f0}


def optimised_spec(coeffs: np.ndarray, periods: int, f0: float = 0.15, name: str = "fourier_opt") -> dict:
    u = _spec_from_coeffs(coeffs, periods, f0)
    return {"name": name, "family": "fourier", "u": u, "ug": np.zeros(len(u))}
