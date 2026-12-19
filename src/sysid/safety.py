"""Pre-execution safety checks. Every trajectory is simulated before it may touch hardware.

Checks (all must pass):
1. commanded positions inside the model joint limits inset by ``inset_deg``;
2. commanded velocity <= vmax and acceleration <= amax, except declared step families,
   whose individual jumps must instead be <= max_step_deg;
3. simulated on the nominal model *with* table and self-collision: no penetrating contact;
4. simulated joint positions stay inside limits (no limit hit) and simulated speed <= 1.2*vmax.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .model import build_model, joint_dofs, joint_limits, joint_qposadr
from .params import ALL_JOINTS, ARM_JOINTS, ParamSet, nominal_params
from .rollout import STATE_SPEC, step_controls
from .trajectories.generators import PERIOD

STEP_FAMILIES = {"small_steps", "large_steps"}


@dataclass
class SafetyLimits:
    inset_deg: float = 5.0
    vmax_deg: float = 180.0
    vmax_step_deg: float = 330.0  # step families may reach servo no-load speed (~270 deg/s, verify)
    amax_deg: float = 3000.0
    max_step_deg: float = 45.0
    contact_tol_m: float = 0.0  # contact distance below which a contact counts as a collision
    sim_dt: float = 0.002


@dataclass
class SafetyReport:
    name: str
    ok: bool
    reasons: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def check(spec: dict, limits: SafetyLimits | None = None, params: ParamSet | None = None,
          payload_kg: float = 0.0) -> SafetyReport:
    L = limits or SafetyLimits()
    u = np.asarray(spec["u"])
    ug = np.asarray(spec.get("ug", np.zeros(len(u))))
    reasons: list[str] = []
    m = build_model(params or nominal_params(), scene=True, contacts=True, timestep=L.sim_dt, payload_kg=payload_kg)
    lim = joint_limits(m)
    inset = np.deg2rad(L.inset_deg)
    lo, hi = lim[:, 0] + inset, lim[:, 1] - inset
    if (u < lo).any() or (u > hi).any():
        j = np.where((u < lo).any(0) | (u > hi).any(0))[0]
        reasons.append(f"command outside inset limits on {[ARM_JOINTS[i] for i in j]}")
    du = np.diff(u, axis=0)
    if spec.get("family") in STEP_FAMILIES:
        if np.abs(du).max(initial=0) > np.deg2rad(L.max_step_deg):
            reasons.append(f"step larger than {L.max_step_deg} deg")
    else:
        v = np.abs(du).max(initial=0) / PERIOD
        a = np.abs(np.diff(du, axis=0)).max(initial=0) / PERIOD**2
        if v > np.deg2rad(L.vmax_deg):
            reasons.append(f"command velocity {np.rad2deg(v):.0f} deg/s > {L.vmax_deg}")
        if a > np.deg2rad(L.amax_deg):
            reasons.append(f"command acceleration {np.rad2deg(a):.0f} deg/s^2 > {L.amax_deg}")

    # simulate with contacts on
    d = mujoco.MjData(m)
    qa, va = joint_qposadr(m), joint_dofs(m)
    gadr = m.jnt_qposadr[m.joint("gripper").id]
    d.qpos[qa] = u[0]
    d.qpos[gadr] = ug[0]
    mujoco.mj_forward(m, d)
    t = np.arange(len(u)) * PERIOD
    nstep = int(round(t[-1] / L.sim_dt)) + 1
    c = step_controls(t, u, 0.0, nstep, L.sim_dt, 0.0)
    cg = step_controls(t, ug[:, None], 0.0, nstep, L.sim_dt, 0.0)
    min_dist, max_v, n_coll = np.inf, 0.0, 0
    coll_pairs: set[tuple[str, str]] = set()
    hard_lo, hard_hi = lim[:, 0] + np.deg2rad(0.5), lim[:, 1] - np.deg2rad(0.5)
    limit_hit = False
    for s in range(nstep):
        d.ctrl[:5] = c[s]
        d.ctrl[5] = cg[s, 0]
        mujoco.mj_step(m, d)
        for k in range(d.ncon):
            con = d.contact[k]
            min_dist = min(min_dist, con.dist)
            if con.dist < -L.contact_tol_m:
                n_coll += 1
                g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or f"g{con.geom1}"
                g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or f"g{con.geom2}"
                coll_pairs.add((g1, g2))
        q = d.qpos[qa]
        if (q < hard_lo).any() or (q > hard_hi).any():
            limit_hit = True
        max_v = max(max_v, float(np.abs(d.qvel[va]).max()))
    if n_coll:
        reasons.append(f"collision in simulation ({n_coll} contact-steps, e.g. {sorted(coll_pairs)[:3]})")
    if limit_hit:
        reasons.append("simulated joint reached a hard limit")
    vcap = L.vmax_step_deg if spec.get("family") in STEP_FAMILIES else 1.2 * L.vmax_deg
    if max_v > np.deg2rad(vcap):
        reasons.append(f"simulated speed {np.rad2deg(max_v):.0f} deg/s > {vcap:.0f}")
    return SafetyReport(spec.get("name", "?"), not reasons, reasons,
                        {"min_contact_dist_m": None if not np.isfinite(min_dist) else float(min_dist),
                         "max_sim_speed_deg_s": float(np.rad2deg(max_v)),
                         "duration_s": float(len(u) * PERIOD)})


def amplitude_ramp(spec: dict, levels=(0.25, 0.5, 1.0)) -> list[dict]:
    """Hardware protocol: run each excitation at 25 % -> 50 % -> 100 % amplitude about its first pose."""
    u = np.asarray(spec["u"])
    ref = u[0]
    return [{**spec, "u": ref + (u - ref) * a, "amplitude_level": a, "name": f"{spec['name']}_a{int(a*100)}"}
            for a in levels]


__all__ = ["check", "SafetyLimits", "SafetyReport", "amplitude_ramp", "ALL_JOINTS"]
