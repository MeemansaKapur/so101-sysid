"""Layered cross-engine parity (context §11), run against engines available on this machine.

Targets
-------
* **pinocchio** (independent rigid-body library, different algorithms: CRBA/RNEA/ABA) loading the
  exported URDF — a genuine second engine;
* **MuJoCo's URDF importer** loading the same URDF — isolates what the *file conversion* loses.
Isaac Sim / PhysX needs an RTX GPU; the same layers are scripted in ``isaac_parity.py`` for a GPU box.

Layers
------
L1 kinematic   every link frame + EE at 1000 random configurations           pass: < 1e-5 m, < 1e-4 rad
L2 inertial    mass, COM, inertia tensor per link (common frame); M(q), g(q)  pass: float tolerance
L3 joint props limits / damping / friction / armature as configured           pass: exact
L4 passive     gravity drop, no friction/damping/actuators, 1 s               report divergence + cause
L5 actuated    replay held-out commands through each engine's servo model     report RMSE vs MuJoCo
"""

from __future__ import annotations

import time

import mujoco
import numpy as np
import pinocchio as pin

from ..data import Trajectory
from ..model import EE_SITE, build_model, joint_dofs, joint_qposadr, joint_limits
from ..params import ALL_JOINTS, ARM_JOINTS, ParamSet
from ..rollout import free_replay
from .urdf_export import export_urdf


def _mj_full_inertia(m: mujoco.MjModel, b: int) -> tuple[np.ndarray, np.ndarray]:
    """COM and inertia tensor about the COM, expressed in the body frame."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.body_iquat[b])
    R = R.reshape(3, 3)
    return m.body_ipos[b].copy(), R @ np.diag(m.body_inertia[b]) @ R.T


class Engines:
    def __init__(self, p: ParamSet):
        self.p = p
        self.urdf = export_urdf(p)
        self.mj = build_model(p)
        self.mjd = mujoco.MjData(self.mj)
        self.pm = pin.buildModelFromXML(self.urdf)
        self.pd = self.pm.createData()
        # MuJoCo URDF importer; fusestatic=false keeps fixed links (base, camera mount, EE frame) as bodies
        self.mu = mujoco.MjModel.from_xml_string(
            self.urdf.replace("<robot name=\"so101\">",
                              "<robot name=\"so101\">\n  <mujoco><compiler fusestatic=\"false\"/></mujoco>", 1))
        self.mud = mujoco.MjData(self.mu)
        self.qadr = joint_qposadr(self.mj, ALL_JOINTS)
        self.pin_q = [self.pm.joints[self.pm.getJointId(j)].idx_q for j in ALL_JOINTS]
        self.mu_q = [self.mu.jnt_qposadr[self.mu.joint(j).id] for j in ALL_JOINTS]
        self.links = [mujoco.mj_id2name(self.mj, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, self.mj.nbody)]

    def set_q(self, q6: np.ndarray):
        self.mjd.qpos[:] = 0
        self.mjd.qpos[self.qadr] = q6
        mujoco.mj_kinematics(self.mj, self.mjd)
        qp = pin.neutral(self.pm)
        qp[self.pin_q] = q6
        pin.forwardKinematics(self.pm, self.pd, qp)
        pin.updateFramePlacements(self.pm, self.pd)
        self.mud.qpos[:] = 0
        self.mud.qpos[self.mu_q] = q6
        mujoco.mj_kinematics(self.mu, self.mud)
        return qp


def l1_kinematic(E: Engines, n: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    lim = joint_limits(E.mj, ALL_JOINTS)
    worst = {"pin_pos": 0.0, "pin_rot": 0.0, "urdfimp_pos": 0.0, "urdfimp_rot": 0.0}
    names = E.links + [EE_SITE]
    for _ in range(n):
        q = rng.uniform(lim[:, 0], lim[:, 1])
        E.set_q(q)
        for nm in names:
            if nm == EE_SITE:
                pm, Rm = E.mjd.site(nm).xpos, E.mjd.site(nm).xmat.reshape(3, 3)
                pu, Ru = E.mud.body(nm).xpos, E.mud.body(nm).xmat.reshape(3, 3)
            else:
                pm, Rm = E.mjd.body(nm).xpos, E.mjd.body(nm).xmat.reshape(3, 3)
                pu, Ru = E.mud.body(nm).xpos, E.mud.body(nm).xmat.reshape(3, 3)
            f = E.pd.oMf[E.pm.getFrameId(nm, pin.FrameType.BODY)]
            worst["pin_pos"] = max(worst["pin_pos"], float(np.linalg.norm(f.translation - pm)))
            worst["pin_rot"] = max(worst["pin_rot"], float(np.linalg.norm(pin.log3(f.rotation.T @ Rm))))
            worst["urdfimp_pos"] = max(worst["urdfimp_pos"], float(np.linalg.norm(pu - pm)))
            worst["urdfimp_rot"] = max(worst["urdfimp_rot"], float(np.linalg.norm(pin.log3(np.asarray(Ru).T @ Rm))))
    worst["n_configs"] = n
    worst["n_frames"] = len(names)
    worst["pass"] = bool(max(worst["pin_pos"], worst["urdfimp_pos"]) < 1e-5 and
                         max(worst["pin_rot"], worst["urdfimp_rot"]) < 1e-4)
    return worst


def _has_site(m, nm):
    try:
        m.site(nm)
        return True
    except KeyError:
        return False


def _frame_mu(E: Engines, nm: str):
    """MuJoCo's URDF importer fuses massless fixed links; recover the EE frame from its parent body."""
    b = E.mj.site_bodyid[E.mj.site(nm).id]
    bn = mujoco.mj_id2name(E.mj, mujoco.mjtObj.mjOBJ_BODY, b)
    Rb = E.mud.body(bn).xmat.reshape(3, 3)
    sp = E.mj.site_pos[E.mj.site(nm).id]
    Rs = np.zeros(9); mujoco.mju_quat2Mat(Rs, E.mj.site_quat[E.mj.site(nm).id])
    return E.mud.body(bn).xpos + Rb @ sp, Rb @ Rs.reshape(3, 3)


def l2_inertial(E: Engines, n_cfg: int = 100, seed: int = 1) -> dict:
    """Per rigid group: each moving joint's body plus its jointless descendants (pinocchio merges
    fixed links into the parent joint), compared as spatial inertias in the joint frame at q = 0."""
    out = {"groups": {}}
    E.set_q(np.zeros(6))
    d = E.mjd
    m = E.mj
    has_joint = {int(m.jnt_bodyid[j]) for j in range(m.njnt)}

    def group_root(b):
        while b not in has_joint and m.body_parentid[b] != 0:
            b = int(m.body_parentid[b])
        return b if b in has_joint else 1

    groups: dict[int, list[int]] = {}
    for b in range(1, m.nbody):
        groups.setdefault(group_root(b), []).append(b)
    worst = {"mass": 0.0, "com": 0.0, "inertia": 0.0}
    for root, members in groups.items():
        Xr = pin.SE3(d.xmat[root].reshape(3, 3).copy(), d.xpos[root].copy())
        Y = pin.Inertia.Zero()
        for b in members:
            if m.body_mass[b] == 0:
                continue
            c, I = _mj_full_inertia(m, b)
            Xb = pin.SE3(d.xmat[b].reshape(3, 3).copy(), d.xpos[b].copy())
            Y += (Xr.inverse() * Xb).act(pin.Inertia(float(m.body_mass[b]), c, I))
        rname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, root)
        jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt) if m.jnt_bodyid[j] == root]
        jid = E.pm.getJointId(jn[0]) if jn else 0
        Yp = E.pm.inertias[jid]
        if jid == 0:  # root link: pinocchio keeps it on the universe; compare in the base frame
            Yp = pin.Inertia.Zero()
            for f in E.pm.frames:
                if f.parentJoint == 0 and f.inertia.mass > 0:
                    Yp += f.placement.act(f.inertia)
        e = {"mass": abs(Y.mass - Yp.mass), "com": float(np.linalg.norm(Y.lever - Yp.lever)),
             "inertia": float(np.abs(Y.inertia - Yp.inertia).max())}
        out["groups"][rname] = {"members": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in members],
                                "mass_kg": float(Y.mass), **{f"err_{k}": v for k, v in e.items()}}
        for k in worst:
            worst[k] = max(worst[k], e[k])
    out["max_group_err"] = worst
    # whole-body checks: total mass, M(q) and g(q) at random configurations
    tot_mj = float(E.mj.body_mass.sum())
    tot_pin = float(sum(I.mass for I in E.pm.inertias))
    tot_mu = float(E.mu.body_mass.sum())
    rng = np.random.default_rng(seed)
    lim = joint_limits(E.mj, ALL_JOINTS)
    mj = build_model(_no_armature(E.p))
    mj.dof_armature[:] = 0.0  # all dofs incl. gripper: URDF engines carry no armature
    d = mujoco.MjData(mj)
    dmu = mujoco.MjData(E.mu)
    M_err = g_err = Mu_err = gu_err = 0.0
    Mfull = np.zeros((mj.nv, mj.nv))
    Mu = np.zeros((E.mu.nv, E.mu.nv))
    vadr = joint_dofs(mj, ALL_JOINTS)
    muv = [E.mu.jnt_dofadr[E.mu.joint(j).id] for j in ALL_JOINTS]
    for _ in range(n_cfg):
        q = rng.uniform(lim[:, 0], lim[:, 1])
        qp = E.set_q(q)
        d.qpos[:] = 0; d.qpos[E.qadr] = q; d.qvel[:] = 0
        mujoco.mj_forward(mj, d)
        mujoco.mj_fullM(mj, d, Mfull)
        Mp = pin.crba(E.pm, E.pd, qp)
        Mp = np.triu(Mp) + np.triu(Mp, 1).T
        gp = pin.computeGeneralizedGravity(E.pm, E.pd, qp)
        iq = E.pin_q
        M_err = max(M_err, float(np.abs(Mfull[np.ix_(vadr, vadr)] - Mp[np.ix_(iq, iq)]).max()))
        g_err = max(g_err, float(np.abs(d.qfrc_bias[vadr] - gp[iq]).max()))
        dmu.qpos[:] = 0; dmu.qpos[E.mu_q] = q; dmu.qvel[:] = 0
        mujoco.mj_forward(E.mu, dmu)
        mujoco.mj_fullM(E.mu, dmu, Mu)
        Mu_noarm = Mu[np.ix_(muv, muv)] - np.diag(E.mu.dof_armature[muv])
        Mu_err = max(Mu_err, float(np.abs(Mfull[np.ix_(vadr, vadr)] - Mu_noarm).max()))
        gu_err = max(gu_err, float(np.abs(d.qfrc_bias[vadr] - dmu.qfrc_bias[muv]).max()))
    out.update({"total_mass_mujoco": tot_mj, "total_mass_pinocchio": tot_pin, "total_mass_urdf_importer": tot_mu,
                "M_maxabs_err_pin": M_err, "g_maxabs_err_pin": g_err, "M_maxabs_err_urdf_importer": Mu_err,
                "g_maxabs_err_urdf_importer": gu_err, "n_configs": n_cfg})
    out["pass"] = bool(abs(tot_mj - tot_pin) < 1e-9 and M_err < 1e-9 and g_err < 1e-9 and gu_err < 1e-9
                       and Mu_err < 1e-9 and max(worst.values()) < 1e-9)
    return out


def _no_armature(p: ParamSet) -> ParamSet:
    q = p.copy()
    q.armature = np.zeros(5)
    return q


def l3_joint_props(E: Engines) -> dict:
    rows = []
    dof = joint_dofs(E.mj, ARM_JOINTS)
    for i, j in enumerate(ARM_JOINTS):
        jid = E.pm.getJointId(j)
        iq = E.pm.joints[jid].idx_q
        iv = E.pm.joints[jid].idx_v
        mu_dof = E.mu.jnt_dofadr[E.mu.joint(j).id]
        rows.append({
            "joint": j,
            "range_mj": E.mj.jnt_range[E.mj.joint(j).id].tolist(),
            "range_pin": [float(E.pm.lowerPositionLimit[iq]), float(E.pm.upperPositionLimit[iq])],
            "range_urdfimp": E.mu.jnt_range[E.mu.joint(j).id].tolist(),
            "damping_mj": float(E.mj.dof_damping[dof[i]]), "damping_pin": float(E.pm.damping[iv]),
            "damping_urdfimp": float(E.mu.dof_damping[mu_dof]),
            "friction_mj": float(E.mj.dof_frictionloss[dof[i]]), "friction_pin": float(E.pm.friction[iv]),
            "friction_urdfimp": float(E.mu.dof_frictionloss[mu_dof]),
            "armature_mj": float(E.mj.dof_armature[dof[i]]), "armature_pin": float(E.pm.armature[iv]),
            "armature_urdfimp": float(E.mu.dof_armature[mu_dof]),
            "effort_pin": float(E.pm.effortLimit[iv]), "tau_max_mj": float(E.mj.actuator_forcerange[E.mj.actuator(j).id, 1]),
            "actuators_urdfimp": int(E.mu.nu),
        })
    mism = []
    for r in rows:
        for k in ("range", "damping", "friction", "armature"):
            for eng in ("pin", "urdfimp"):
                a, b = np.asarray(r[f"{k}_mj"]), np.asarray(r[f"{k}_{eng}"])
                if not np.allclose(a, b, atol=1e-9):
                    mism.append(f"{r['joint']}.{k}: mujoco {np.round(a, 6).tolist()} vs {eng} {np.round(b, 6).tolist()}")
    return {"rows": rows, "mismatches": mism, "pass": not mism}


# ------------------------------------------------------------------------- L4 passive dynamics
def _pin_rk4(E: Engines, q0: np.ndarray, T: float, dt: float, tau_fn=None) -> np.ndarray:
    q = pin.neutral(E.pm); q[E.pin_q] = q0
    v = np.zeros(E.pm.nv)
    out = []
    n = int(round(T / dt))

    def f(q, v, t):
        tau = np.zeros(E.pm.nv) if tau_fn is None else tau_fn(q, v, t)
        return v, pin.aba(E.pm, E.pd, q, v, tau)

    for k in range(n):
        t = k * dt
        k1q, k1v = f(q, v, t)
        k2q, k2v = f(q + 0.5 * dt * k1q, v + 0.5 * dt * k1v, t + 0.5 * dt)
        k3q, k3v = f(q + 0.5 * dt * k2q, v + 0.5 * dt * k2v, t + 0.5 * dt)
        k4q, k4v = f(q + dt * k3q, v + dt * k3v, t + dt)
        q = q + dt / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        out.append(q[E.pin_q].copy())
    return np.array(out)


def l4_passive(E: Engines, q0: np.ndarray | None = None, T: float = 1.0) -> dict:
    q0 = np.deg2rad([20, -30, 40, 30, 10, 0]) if q0 is None else q0
    p0 = E.p.copy()
    p0.damping[:] = 0; p0.frictionloss[:] = 0; p0.armature[:] = 0
    res = {}
    ref = None
    for label, dt, integ in (("mujoco_rk4_0.1ms", 1e-4, "rk4"), ("mujoco_implicitfast_0.5ms", 5e-4, "implicitfast"),
                             ("mujoco_implicitfast_2ms", 2e-3, "implicitfast")):
        m = build_model(p0, timestep=dt, integrator=integ)
        m.dof_damping[:] = 0; m.dof_frictionloss[:] = 0; m.dof_armature[:] = 0  # all dofs, incl. gripper
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION | mujoco.mjtDisableBit.mjDSBL_LIMIT
        d = mujoco.MjData(m)
        qa = joint_qposadr(m, ALL_JOINTS)
        d.qpos[qa] = q0
        traj = []
        for _ in range(int(round(T / dt))):
            mujoco.mj_step(m, d)
            traj.append(d.qpos[qa].copy())
        res[label] = np.array(traj)
    t0 = time.time()
    res["pinocchio_rk4_0.1ms"] = _pin_rk4(E, q0, T, 1e-4)
    pin_s = time.time() - t0
    ref = res["mujoco_rk4_0.1ms"]
    out = {"T_s": T, "q0_deg": np.rad2deg(q0).tolist(), "pin_seconds": pin_s, "divergence_deg": {}}
    horizons = [h for h in (0.05, 0.1, 0.25, 0.5, 1.0) if h <= T + 1e-9]
    for k, v in res.items():
        if k == "mujoco_rk4_0.1ms":
            continue
        step = int(round(len(ref) / len(v)))
        r = ref[step - 1::step][: len(v)]
        dv = np.rad2deg(np.abs(v[: len(r)] - r).max(1))
        tv = (np.arange(len(dv)) + 1) * T / len(dv)
        out["divergence_deg"][k] = {f"{h:g}s": float(dv[tv <= h + 1e-9].max()) for h in horizons}
    out["note"] = ("free fall of an undamped 6-link chain is chaotic: divergence from any numerical difference "
                   "grows exponentially, so the meaningful numbers are the short horizons")
    return out


# ------------------------------------------------------------------------- L5 actuated replay
def pin_servo_replay(E: Engines, tr: Trajectory, p: ParamSet, dt: float = 2.5e-4, v_s: float = 0.02,
                     scale_fric: np.ndarray | None = None, scale_damp: np.ndarray | None = None) -> np.ndarray:
    """Replay logged commands in pinocchio with an explicit servo + joint model:
    tau = clip(kp (u - q_meas) - kv qdot) - damping*qdot - f*tanh(qdot/v_s), armature added to M.
    (No constraint-based dry friction in a plain ABA engine: tanh is the usual smooth stand-in.)"""
    pm = E.pm.copy()
    pd = pm.createData()
    iv = [pm.joints[pm.getJointId(j)].idx_v for j in ARM_JOINTS]
    arm = np.zeros(pm.nv); arm[iv] = p.armature
    pm.armature = arm
    fr = p.frictionloss * (1 if scale_fric is None else scale_fric)
    dm = p.damping * (1 if scale_damp is None else scale_damp)
    t_cmd, u = tr.t, tr.u
    q = pin.neutral(pm); q[E.pin_q[:5]] = tr.q_filled()[0] - p.q0_offset
    v = np.zeros(pm.nv)
    T_end = t_cmd[-1]
    n = int(np.ceil(T_end / dt)) + 1
    hist_t = dt * np.arange(n + 1)
    hist = np.empty((n + 1, 5)); hist[0] = q[E.pin_q[:5]]
    deliver = t_cmd + p.delay_s
    k = 0
    target = u[0] - p.q0_offset
    ivq = E.pin_q[:5]

    def acc(q, v, target):
        qa, va = q[ivq], v[iv]
        tau = np.zeros(pm.nv)
        tau[iv] = np.clip(p.kp * (target - qa) - p.kv * va, -p.tau_max, p.tau_max) - dm * va - fr * np.tanh(va / v_s)
        return pin.aba(pm, pd, q, v, tau)

    for s in range(n):
        ts = s * dt
        while k < len(deliver) and deliver[k] <= ts:
            target = u[k] - p.q0_offset
            k += 1
        k1v = acc(q, v, target); k1q = v
        k2v = acc(q + 0.5 * dt * k1q, v + 0.5 * dt * k1v, target); k2q = v + 0.5 * dt * k1v
        k3v = acc(q + 0.5 * dt * k2q, v + 0.5 * dt * k2v, target); k3q = v + 0.5 * dt * k2v
        k4v = acc(q + dt * k3q, v + dt * k3v, target); k4q = v + dt * k3v
        q = q + dt / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        hist[s + 1] = q[ivq]
    return np.stack([np.interp(tr.t, hist_t, hist[:, j]) for j in range(5)], 1) + p.q0_offset


def l5_actuated(E: Engines, trajs: list[Trajectory], p: ParamSet, reident_trajs: list[Trajectory] | None = None,
                log=print) -> dict:
    """RMSE of each engine's replay vs the MuJoCo identified model (and vs 'measured').
    'naive' = MuJoCo values mapped 1:1; 're-identified' = pinocchio's friction/damping fitted to MuJoCo
    outputs on training-like data (the parity-as-modelling-problem step)."""
    from scipy.optimize import least_squares
    mj_pred = {tr.name: free_replay(tr, p) for tr in trajs}
    out = {"naive": {}, "reidentified": {}}
    for tr in trajs:
        pp = pin_servo_replay(E, tr, p)
        out["naive"][tr.name] = {"rmse_vs_mujoco_deg": float(np.rad2deg(np.sqrt(np.mean((pp - mj_pred[tr.name]) ** 2)))),
                                 "rmse_vs_measured_deg": float(np.rad2deg(np.sqrt(np.nanmean((pp - tr.q) ** 2)))),
                                 "mujoco_rmse_vs_measured_deg": float(np.rad2deg(np.sqrt(np.nanmean((mj_pred[tr.name] - tr.q) ** 2))))}
    if reident_trajs:
        ref = {tr.name: free_replay(tr, p) for tr in reident_trajs}

        def r(z):
            sf, sd = np.exp(z[:5]), np.exp(z[5:])
            return np.concatenate([np.rad2deg(pin_servo_replay(E, tr, p, scale_fric=sf, scale_damp=sd) - ref[tr.name]).ravel()
                                   for tr in reident_trajs])
        t0 = time.time()
        sol = least_squares(r, np.zeros(10), diff_step=0.02, max_nfev=12, x_scale=1.0)
        sf, sd = np.exp(sol.x[:5]), np.exp(sol.x[5:])
        out["reident_scales"] = {"friction": sf.tolist(), "damping": sd.tolist(), "seconds": time.time() - t0,
                                 "cost0": float(0.5 * np.sum(r(np.zeros(10)) ** 2)), "cost": float(sol.cost)}
        log(f"[parity L5] re-identified pinocchio friction x{np.round(sf, 2)} damping x{np.round(sd, 2)}")
        for tr in trajs:
            pp = pin_servo_replay(E, tr, p, scale_fric=sf, scale_damp=sd)
            out["reidentified"][tr.name] = {
                "rmse_vs_mujoco_deg": float(np.rad2deg(np.sqrt(np.mean((pp - mj_pred[tr.name]) ** 2)))),
                "rmse_vs_measured_deg": float(np.rad2deg(np.sqrt(np.nanmean((pp - tr.q) ** 2))))}
    return out
