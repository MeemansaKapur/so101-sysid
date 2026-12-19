"""Staged output-error identification.

Stage 0  noise sigma from quasi-static segments (residual weights)
Stage 1  delay initial guess by command/measurement cross-correlation on chirps
Stage 2  per-joint fits on that joint's single-joint excitations {kp, damping, frictionloss,
         armature, tau_max, delay}; delay init for stage 3 = median of the 5 estimates
Stage 3  joint refinement: all 25 joint params + delay on the whole training mix (captures
         coupling through gravity and the mass matrix)
Stage 4  identifiability at the optimum -> prune -> refit with the pruned set fixed to nominal

q0 offsets are *not* fitted here: they come from the static kinematic calibration
(calibration.py) and are held fixed, so they cannot absorb gravity/friction errors.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc

from .data import Trajectory
from .identifiability import Identifiability, analyze, prune
from .objective import Objective, estimate_noise_sigma
from .params import ARM_JOINTS, ParamSet, ParamSpace, joint_param_names, nominal_params
from .rollout import WindowedProblem

DYN_KINDS = ("kp", "damping", "frictionloss", "armature", "tau_max")
SINGLE_JOINT_FAMILIES = {"small_steps", "large_steps", "chirp", "sweep"}


@dataclass
class FitConfig:
    window_s: float = 1.5
    burn_in: int = 3
    lam: float = 1.0
    fd_step: float = 1e-2
    max_nfev_stage2: int = 25
    max_nfev_stage3: int = 30
    multistart: int = 0              # LHS starts per joint in stage 2 (0 = nominal start only)
    prune: bool = True
    rel_ci_max: float = 1.0          # prune if relative 95 % CI (autocorr.-corrected) > 100 %
    corr_max: float = 0.995          # ... or |corr| above this with a better-determined partner
    skip_stage2: bool = False
    ftol: float = 1e-6
    xtol: float = 1e-6
    verbose: bool = False


@dataclass
class StageResult:
    name: str
    names: list[str]
    x: np.ndarray
    cost: float
    cost0: float
    nfev: int
    njev: int
    seconds: float
    extra: dict = field(default_factory=dict)


@dataclass
class IdentResult:
    params: ParamSet
    free: list[str]
    fixed_by_pruning: list[tuple[str, str]]
    sigma: np.ndarray
    delay_xcorr: float
    stages: list[StageResult]
    ident_full: Identifiability | None
    ident_final: Identifiability | None
    space_full: ParamSpace | None
    space_final: ParamSpace | None
    seconds: float
    objective_final: Objective | None = None


# ------------------------------------------------------------------------------ stage 1
def xcorr_delay(trajs: list[Trajectory], max_lag_s: float = 0.08, res_s: float = 0.0005) -> float:
    """Lag maximising the cross-correlation of commanded and measured *velocity* (median over the
    excited joints of every chirp). Includes servo phase lag, so it over-estimates the pure delay;
    used only as an initial guess."""
    lags = []
    for tr in trajs:
        joints = [tr.meta["joint"]] if "joint" in tr.meta else range(5)
        tt = np.arange(tr.t[0], tr.t[-1], res_s)
        for j in joints:
            if np.ptp(tr.u[:, j]) < 1e-3:
                continue
            k = np.searchsorted(tr.t, tt, side="right") - 1
            u = tr.u[k, j]                          # ZOH command
            q = np.interp(tt, tr.t, tr.q_filled()[:, j])
            du, dq = np.gradient(u), np.gradient(q)
            du -= du.mean(); dq -= dq.mean()
            nl = int(max_lag_s / res_s)
            c = np.array([du[:len(du) - L] @ dq[L:] for L in range(nl)])
            L = int(np.argmax(c))
            if 0 < L < nl - 1:  # parabolic peak refinement
                a, b, cc = c[L - 1], c[L], c[L + 1]
                L = L + 0.5 * (a - cc) / (a - 2 * b + cc)
            lags.append(L * res_s)
    return float(np.median(lags)) if lags else 0.0


# ------------------------------------------------------------------------------ helpers
class _Cached:
    """least_squares calls fun(x) then jac(x); reuse r(x) as the FD base point."""

    def __init__(self, obj: Objective):
        self.obj = obj
        self.x = None
        self.r = None

    def fun(self, x):
        self.x, self.r = x.copy(), self.obj.residuals(x)
        return self.r

    def jac(self, x):
        r0 = self.r if self.x is not None and np.array_equal(x, self.x) else None
        return self.obj.jacobian(x, r0=r0)


def run_ls(obj: Objective, x0: np.ndarray, max_nfev: int, cfg: FitConfig, name: str) -> StageResult:
    t0 = time.time()
    lo, hi = obj.space.bounds()
    x0 = obj.space.clip(x0)
    c = _Cached(obj)
    nf0 = obj.nfev
    r0 = obj.residuals(x0)
    res = least_squares(c.fun, x0, jac=c.jac, bounds=(lo, hi), method="trf", x_scale="jac",
                        max_nfev=max_nfev, ftol=cfg.ftol, xtol=cfg.xtol, gtol=1e-8,
                        verbose=2 if cfg.verbose else 0)
    return StageResult(name, list(obj.space.names), res.x, float(res.cost), 0.5 * float(r0 @ r0),
                       obj.nfev - nf0, int(res.njev or 0), time.time() - t0,
                       {"status": int(res.status), "message": str(res.message)})


def lhs_starts(space: ParamSpace, n: int, seed: int, spread: float = 1.0) -> np.ndarray:
    """Latin-hypercube starts in x-space, within ±spread (log units) of nominal and inside bounds."""
    lo, hi = space.bounds()
    lo, hi = np.maximum(lo, -spread), np.minimum(hi, spread)
    smp = qmc.LatinHypercube(d=space.n, seed=seed).random(n)
    return lo + smp * (hi - lo)


def _jparams(j: int) -> list[str]:
    return joint_param_names(DYN_KINDS, [ARM_JOINTS[j]])


# ------------------------------------------------------------------------------ main entry
def identify(train: list[Trajectory], cfg: FitConfig | None = None, nominal: ParamSet | None = None,
             q0_offset: np.ndarray | None = None, log=print) -> IdentResult:
    cfg = cfg or FitConfig()
    T0 = time.time()
    nominal = (nominal or nominal_params()).copy()
    base = nominal.copy()
    base.q0_offset = np.zeros(5) if q0_offset is None else np.asarray(q0_offset, float)
    stages: list[StageResult] = []

    sigma = estimate_noise_sigma(train)
    chirps = [t for t in train if t.family == "chirp"] or train
    d_xc = xcorr_delay(chirps)
    base.delay_s = d_xc
    log(f"[stage0] noise sigma (deg) = {np.round(np.rad2deg(sigma), 4)}")
    log(f"[stage1] xcorr delay init = {1e3 * d_xc:.1f} ms")

    current = base.copy()
    # ---- stage 2: per-joint
    if not cfg.skip_stage2:
        delays = []
        for j in range(5):
            sub = [t for t in train if t.family in SINGLE_JOINT_FAMILIES and t.meta.get("joint") == j]
            if not sub:
                continue
            prob = WindowedProblem(sub, window_s=cfg.window_s, burn_in=cfg.burn_in)
            space = ParamSpace(_jparams(j) + ["delay_s"], nominal, fixed=current)
            jw = np.zeros(5); jw[j] = 1.0   # score only the excited joint: the others still carry nominal params
            obj = Objective(prob, space, sigma, cfg.lam, fd_step=cfg.fd_step, joint_weights=jw)
            x_start = space.to_x(current)
            starts = [x_start] + (list(lhs_starts(space, cfg.multistart, seed=j)) if cfg.multistart else [])
            results = [run_ls(obj, xs, cfg.max_nfev_stage2, cfg, f"stage2_{ARM_JOINTS[j]}") for xs in starts]
            best = min(results, key=lambda r: r.cost)
            if len(results) > 1:
                best.extra["multistart_costs"] = [r.cost for r in results]
                best.extra["multistart_x"] = [r.x.tolist() for r in results]
            stages.append(best)
            pj = space.from_x(best.x)
            for n in _jparams(j):
                current.set(n, pj.get(n))
            delays.append(pj.delay_s)
            log(f"[stage2] {ARM_JOINTS[j]:13s} cost {best.cost0:10.1f} -> {best.cost:10.1f}  "
                f"({best.nfev} fev, {best.seconds:.1f}s, {len(results)} start(s)) delay {1e3 * pj.delay_s:.1f} ms")
        if delays:
            current.delay_s = float(np.median(delays))

    # ---- stage 3: joint refinement
    prob = WindowedProblem(train, window_s=cfg.window_s, burn_in=cfg.burn_in)
    names_full = joint_param_names(DYN_KINDS) + ["delay_s"]
    space_full = ParamSpace(names_full, nominal, fixed=current)
    obj = Objective(prob, space_full, sigma, cfg.lam, fd_step=cfg.fd_step)
    st3 = run_ls(obj, space_full.to_x(current), cfg.max_nfev_stage3, cfg, "stage3_joint")
    stages.append(st3)
    current = space_full.from_x(st3.x)
    log(f"[stage3] joint fit cost {st3.cost0:.1f} -> {st3.cost:.1f} ({st3.nfev} fev, {st3.seconds:.1f}s), "
        f"{prob.nwin} windows, {prob.nsamp} samples")

    # ---- stage 4: identifiability, prune, refit
    J = obj.jacobian(st3.x, central=True)
    r = obj.residuals(st3.x)
    rows = obj.data_rows()
    ident_full = analyze(J[rows], r[rows], st3.x, space_full, prob.win_slices)
    fixed, reasons = ([], [])
    space_final, ident_final, obj_final = space_full, ident_full, obj
    if cfg.prune:
        out = prune_refit(obj, ident_full, st3.x, cfg, log=log)
        if out is not None:
            current, space_final, obj_final, ident_final, reasons, st4 = out
            stages.append(st4)
    return IdentResult(current, list(space_final.names), reasons, sigma, d_xc, stages, ident_full, ident_final,
                       space_full, space_final, time.time() - T0, obj_final)


def prune_refit(obj: Objective, ident: Identifiability, x_hat: np.ndarray, cfg: FitConfig,
                corr_max: float | None = None, rel_ci_max: float | None = None, log=print):
    """Fix poorly determined parameters to nominal and refit the rest. Returns None if nothing is pruned,
    else (params, space, objective, identifiability, reasons, stage_result)."""
    space = obj.space
    corr_max = cfg.corr_max if corr_max is None else corr_max
    rel_ci_max = cfg.rel_ci_max if rel_ci_max is None else rel_ci_max
    fixed, reasons = prune(ident, space, rel_ci_max=rel_ci_max, corr_max=corr_max)
    if not fixed:
        return None
    current = space.from_x(x_hat)
    keep = [n for n in space.names if n not in fixed]
    fixed_vals = current.copy()
    for n in fixed:
        fixed_vals.set(n, space.nominal.get(n))
    sp = ParamSpace(keep, space.nominal, fixed=fixed_vals)
    ob = Objective(obj.prob, sp, obj.sigma, obj.lam, fd_step=obj.fd_step)
    st = run_ls(ob, sp.to_x(fixed_vals), cfg.max_nfev_stage3, cfg, "stage4_pruned")
    params = sp.from_x(st.x)
    J = ob.jacobian(st.x, central=True)
    r = ob.residuals(st.x)
    rows = ob.data_rows()
    idf = analyze(J[rows], r[rows], st.x, sp, obj.prob.win_slices)
    log(f"[stage4] pruned {len(fixed)} params (rel CI > {rel_ci_max:g}, |corr| > {corr_max:g}); "
        f"refit cost {st.cost:.1f} ({st.seconds:.1f}s)")
    for n, why in reasons:
        log(f"         fixed {n}: {why}")
    return params, sp, ob, idf, reasons, st


# ------------------------------------------------------------------------------ global check
def cma_check(obj: Objective, x0: np.ndarray, sigma0: float = 0.3, max_evals: int = 3000, seed: int = 0,
              popsize: int | None = None) -> dict:
    """CMA-ES from the same bounds; if it beats trf, the landscape is multimodal."""
    import cma

    lo, hi = obj.space.bounds()
    opts = {"bounds": [list(lo), list(hi)], "seed": seed + 1, "maxfevals": max_evals, "verbose": -9}
    if popsize:
        opts["popsize"] = popsize
    es = cma.CMAEvolutionStrategy(list(obj.space.clip(x0)), sigma0, opts)
    t0 = time.time()
    hist = []
    while not es.stop():
        X = np.array(es.ask())
        R = obj.residuals_many(X)
        f = [0.5 * float(r @ r) for r in R]
        es.tell(list(X), f)
        hist.append(min(f))
    return {"x": np.array(es.result.xbest), "cost": float(es.result.fbest), "evals": int(es.result.evaluations),
            "seconds": time.time() - t0, "history": hist}


def bootstrap(obj: Objective, x_hat: np.ndarray, B: int = 30, seed: int = 0, max_nfev: int = 8,
              cfg: FitConfig | None = None, log=print) -> np.ndarray:
    """Moving-block bootstrap: resample windows (blocks of window_s) with replacement within each
    trajectory, refit from x_hat. Returns (B, p) parameter vectors in x-space."""
    cfg = cfg or FitConfig()
    prob = obj.prob
    rng = np.random.default_rng(seed)
    out = []
    win_traj = np.array([w.traj for w in prob.windows])
    for b in range(B):
        counts = np.zeros(prob.nwin)
        for ti in np.unique(win_traj):
            idx = np.where(win_traj == ti)[0]
            pick = rng.choice(idx, size=len(idx), replace=True)
            np.add.at(counts, pick, 1)
        sw = counts[prob.g_w]
        ob = Objective(prob, obj.space, obj.sigma, obj.lam, obj.x_prior, obj.fd_step, sample_weights=sw)
        res = run_ls(ob, x_hat, max_nfev, cfg, f"boot{b}")
        out.append(res.x)
        if (b + 1) % 5 == 0:
            log(f"[bootstrap] {b + 1}/{B}")
    return np.array(out)
