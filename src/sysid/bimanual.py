"""Bimanual mounting study (context §12.1, JD bullet "workspace/mounting studies for bimanual setups").

Two SO-101s on a table, bases at (0, ±s/2) facing +x, each yawed inward by ``psi``. For every mounting
(s, psi) we compute, on a voxel grid of the shared table workspace in front of the pair:

* single-arm reachability (position IK success inside joint limits inset 5°, multi-start),
* **dual reachability** (both arms reach the voxel: handovers, bimanual grasps),
* manipulability (Yoshikawa, position Jacobian) of the *worse* arm on each dual voxel,
* base clearance (bases closer than the 0.12 m footprint+margin are infeasible),
* **collision-free overlap**: for each dual-reachable voxel (subsampled), both arms solve IK for a
  handover (grippers 6 cm apart across the voxel) in a two-arm MuJoCo model; the voxel counts only if
  no collision geometry of one arm intersects the other's.

Efficiency: the pan joint rotates about the base z axis, so single-arm reachability depends only on
(r, z) plus |azimuth| <= pan limit. One (r, z) IK map is computed once and reused for every mounting.
Without the collision term the optimum degenerates to the smallest separation (maximal overlap, arms
inside each other); with it, the trade-off between overlap and interference is explicit.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import mujoco
import numpy as np

from . import plots
from .model import REPO_ROOT, Kinematics
from .trajectories.generators import CENTER, DEG

PAN_LIMIT = (110 - 5) * DEG


def reach_map(r_grid: np.ndarray, z_grid: np.ndarray, n_starts: int = 6, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Reachability and manipulability on the (r, z) half-plane at azimuth 0."""
    kin = Kinematics()
    rng = np.random.default_rng(seed)
    lo, hi = kin.lim[:, 0] + 5 * DEG, kin.lim[:, 1] - 5 * DEG
    R = np.zeros((len(r_grid), len(z_grid)), bool)
    W = np.zeros((len(r_grid), len(z_grid)))
    jacp = np.zeros((3, kin.m.nv))
    starts = [CENTER.copy()] + [rng.uniform(lo, hi) for _ in range(n_starts - 1)]
    for i, r in enumerate(r_grid):
        for k, z in enumerate(z_grid):
            target = np.array([r, 0.0, z])
            best = None
            for q0 in starts:
                q0 = q0.copy(); q0[0] = 0.0
                q, ok = kin.ik(target, q0, iters=150, tol=2e-4)
                if ok:
                    kin.d.qpos[:] = 0; kin.d.qpos[kin.qadr] = q
                    mujoco.mj_kinematics(kin.m, kin.d); mujoco.mj_comPos(kin.m, kin.d)
                    mujoco.mj_jacSite(kin.m, kin.d, jacp, None, kin.site)
                    J = jacp[:, kin.dof]
                    w = float(np.sqrt(max(np.linalg.det(J @ J.T), 0)))
                    best = w if best is None else max(best, w)
            if best is not None:
                R[i, k] = True
                W[i, k] = best
    return R, W


def pair_model(s: float, psi: float) -> mujoco.MjModel:
    from .model import load_spec
    w = mujoco.MjSpec()
    for prefix, side in (("L_", +1), ("R_", -1)):
        arm = load_spec()
        yaw = -side * psi
        f = w.worldbody.add_frame(pos=[0.0, side * s / 2, 0.0], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f.attach_body(arm.body("base"), prefix, "")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return w.compile()


def collision_free_fraction(s: float, psi: float, pts: np.ndarray, dual: np.ndarray, kin: Kinematics,
                            max_vox: int = 120, seed: int = 0) -> tuple[float, int]:
    """Share of (subsampled) dual voxels where a handover pose is free of arm-arm collisions."""
    idx = np.where(dual)[0]
    if len(idx) == 0:
        return 0.0, 0
    rng = np.random.default_rng(seed)
    idx = rng.choice(idx, size=min(max_vox, len(idx)), replace=False)
    m = pair_model(s, psi)
    d = mujoco.MjData(m)
    qadr = {pre: [m.jnt_qposadr[m.joint(pre + j).id] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex",
                                                                 "wrist_flex", "wrist_roll")] for pre in ("L_", "R_")}
    body_side = np.array([(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")[:2] for b in range(m.nbody)])
    free = 0
    for v in idx:
        p = pts[v]
        ok_all = True
        for pre, side in (("L_", +1), ("R_", -1)):
            target = p + np.array([0, side * 0.03, 0])
            base = np.array([0.0, side * s / 2, 0.0]); yaw = -side * psi
            c, sn = np.cos(-yaw), np.sin(-yaw)
            dd = target - base
            local = np.array([c * dd[0] - sn * dd[1], sn * dd[0] + c * dd[1], dd[2]])
            q0 = CENTER.copy(); q0[0] = np.arctan2(local[1], local[0])
            q, ok = kin.ik(local, q0, iters=150, tol=1e-3)
            ok_all &= ok
            d.qpos[qadr[pre]] = q
        if not ok_all:
            continue
        mujoco.mj_forward(m, d)
        hit = False
        for k in range(d.ncon):
            con = d.contact[k]
            if con.dist < 0 and body_side[m.geom_bodyid[con.geom1]] != body_side[m.geom_bodyid[con.geom2]]:
                hit = True
                break
        free += not hit
    return free / len(idx), len(idx)


def evaluate_mounting(s: float, psi: float, R, W, r_grid, z_grid, pts: np.ndarray) -> dict:
    """pts: (n,3) voxel centres in the table frame (x forward, y left, z up)."""
    dual = np.ones(len(pts), bool)
    wmin = np.full(len(pts), np.inf)
    each = []
    for side in (+1, -1):
        base = np.array([0.0, side * s / 2, 0.0])
        yaw = -side * psi  # toe-in: left arm (y>0) yaws right, right arm yaws left
        c, sn = np.cos(-yaw), np.sin(-yaw)
        d = pts - base
        x = c * d[:, 0] - sn * d[:, 1]
        y = sn * d[:, 0] + c * d[:, 1]
        r = np.hypot(x, y)
        az = np.arctan2(y, x)
        ir = np.clip(np.searchsorted(r_grid, r) - 1, 0, len(r_grid) - 2)
        iz = np.clip(np.searchsorted(z_grid, d[:, 2]) - 1, 0, len(z_grid) - 2)
        # a voxel is reachable if all 4 surrounding (r, z) nodes are (conservative)
        ok = (R[ir, iz] & R[ir + 1, iz] & R[ir, iz + 1] & R[ir + 1, iz + 1] & (np.abs(az) <= PAN_LIMIT)
              & (r <= r_grid[-1]) & (d[:, 2] >= z_grid[0]) & (d[:, 2] <= z_grid[-1]))
        w = np.minimum.reduce([W[ir, iz], W[ir + 1, iz], W[ir, iz + 1], W[ir + 1, iz + 1]])
        each.append(ok)
        dual &= ok
        wmin = np.minimum(wmin, np.where(ok, w, np.inf))
    return {"s": s, "psi_deg": float(np.rad2deg(psi)), "single_any": float(np.mean(each[0] | each[1])),
            "dual_frac": float(dual.mean()), "dual_mask": dual,
            "dual_manip_mean": float(np.mean(wmin[dual])) if dual.any() else 0.0,
            "feasible_base": bool(s >= 0.12)}


def run(out: Path | None = None, log=print) -> dict:
    out = Path(out or REPO_ROOT / "reports" / "bimanual")
    out.mkdir(parents=True, exist_ok=True)
    r_grid = np.linspace(0.0, 0.42, 43)
    z_grid = np.linspace(0.0, 0.30, 31)
    R, W = reach_map(r_grid, z_grid)
    log(f"[bimanual] single-arm (r,z) reach map: {R.mean() * 100:.0f}% of nodes reachable")
    # shared task workspace: table region in front of the pair, three working heights
    xs = np.arange(0.05, 0.45, 0.02)
    ys = np.arange(-0.40, 0.401, 0.02)
    zs = np.array([0.03, 0.10, 0.18])
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    seps = np.round(np.arange(0.15, 0.701, 0.05), 3)
    psis = np.arange(-30, 31, 10) * DEG
    res = [[evaluate_mounting(s, p, R, W, r_grid, z_grid, pts) for p in psis] for s in seps]
    kin = Kinematics()
    for row in res:
        for c in row:
            c["collision_free_share"], c["n_checked"] = collision_free_fraction(
                c["s"], np.deg2rad(c["psi_deg"]), pts, c["dual_mask"], kin)
            c["dual_free_frac"] = c["dual_frac"] * c["collision_free_share"]
        log(f"[bimanual] s={row[0]['s']:.2f}: dual {[round(c['dual_frac'], 2) for c in row]} "
            f"collision-free share {[round(c['collision_free_share'], 2) for c in row]}")
    dual = np.array([[c["dual_free_frac"] for c in row] for row in res])
    manip = np.array([[c["dual_manip_mean"] for c in row] for row in res])
    score = dual * manip / max((dual * manip).max(), 1e-12)
    i, j = np.unravel_index(np.argmax(score), score.shape)
    best = res[i][j]
    log(f"[bimanual] recommended: separation {best['s']:.2f} m, toe-in {best['psi_deg']:.0f} deg, dual-reachable "
        f"{best['dual_frac'] * 100:.1f}% of the shared grid ({best['collision_free_share'] * 100:.0f}% of it collision-free "
        f"for a handover), mean worse-arm manipulability {best['dual_manip_mean']:.4f}")
    plots._style()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, M, t in ((axes[0], dual * 100, "collision-free dual-reachable share [%]"),
                     (axes[1], score, "score = dual share × manipulability (norm.)")):
        im = ax.imshow(M.T, origin="lower", aspect="auto", cmap="Blues",
                       extent=[seps[0] - 0.025, seps[-1] + 0.025, -35, 35])
        ax.plot(best["s"], best["psi_deg"], "o", mfc="none", mec=plots.S2, ms=12, mew=2)
        ax.set_xlabel("base separation s [m]"); ax.set_ylabel("toe-in yaw ψ [deg]"); ax.set_title(t)
        fig.colorbar(im, ax=ax, fraction=0.05)
    plots._save(fig, out / "bimanual_sweep.png")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    dm = best["dual_mask"].reshape(X.shape)
    for k, ax in enumerate(axes):
        ax.imshow(dm[:, :, k].T, origin="lower", cmap="Blues", vmin=0, vmax=1.4,
                  extent=[xs[0] - 0.01, xs[-1] + 0.01, ys[0] - 0.01, ys[-1] + 0.01])
        for side in (+1, -1):
            ax.plot(0, side * best["s"] / 2, "s", color=plots.S2, ms=9)
        ax.set_title(f"z = {zs[k]:.2f} m"); ax.set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    fig.suptitle(f"Dual-reachable voxels (blue), s = {best['s']:.2f} m, ψ = {best['psi_deg']:.0f}°; squares = bases",
                 color=plots.INK)
    plots._save(fig, out / "bimanual_best_topview.png")
    summary = {"recommended": {k: v for k, v in best.items() if k != "dual_mask"},
               "separations_m": seps.tolist(), "toe_in_deg": np.rad2deg(psis).tolist(),
               "dual_free_frac": dual.tolist(), "dual_manip_mean": manip.tolist(),
               "dual_frac_ignoring_collision": [[c["dual_frac"] for c in row] for row in res],
               "grid": {"x": [float(xs[0]), float(xs[-1])], "y": [float(ys[0]), float(ys[-1])], "z": zs.tolist(),
                        "res_m": 0.02},
               "limitations": "position-only IK (no orientation constraint); arm-arm collision checked at one "
                              "handover pose per voxel (grippers 6 cm apart), not along motions; 120 voxels sampled"}
    (out / "bimanual.json").write_text(json.dumps(summary, indent=1))
    return summary
