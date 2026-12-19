"""Build MuJoCo models of the SO-101 from the pinned MJCF and a ParamSet.

``build_model`` is a pure function: (options, ParamSet) -> MjModel. The XML is compiled
once per structural variant (timestep, payload, scene...) and cached; parameters are
then written straight into MjModel fields, which is orders of magnitude faster than
regenerating XML for each of the thousands of evaluations a fit makes.
"""

from __future__ import annotations

import copy
import functools
from pathlib import Path

import mujoco
import numpy as np

from .params import ALL_JOINTS, ARM_JOINTS, ParamSet

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "models" / "so101"
MJCF_PATH = MODEL_DIR / "so101.xml"
SCENE_PATH = MODEL_DIR / "scene.xml"
EE_SITE = "gripperframe"
GRIPPER_HOLD = 0.0  # rad, gripper is commanded to a constant during arm identification

INTEGRATORS = {
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
    "rk4": mujoco.mjtIntegrator.mjINT_RK4,
    "euler": mujoco.mjtIntegrator.mjINT_EULER,
}


def load_spec(scene: bool = False) -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(SCENE_PATH if scene else MJCF_PATH))


def add_payload(spec: mujoco.MjSpec, mass_kg: float, radius: float = 0.012) -> None:
    """Attach a small sphere payload at the gripper frame (held object, for generalisation tests)."""
    if mass_kg <= 0:
        return
    grip = spec.body("gripper")
    site = next(s for s in grip.sites if s.name == EE_SITE)
    b = grip.add_body(name="payload", pos=site.pos)
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0], mass=mass_kg,
               contype=0, conaffinity=0, rgba=[0.2, 0.6, 1.0, 1.0])


@functools.lru_cache(maxsize=32)
def _compiled(scene: bool, payload_kg: float, mass_scale_key: tuple | None) -> mujoco.MjModel:
    spec = load_spec(scene)
    add_payload(spec, payload_kg)
    if mass_scale_key is not None:
        for body_name, s in mass_scale_key:
            b = spec.body(body_name)
            b.mass *= s
            b.fullinertia = [v * s for v in b.fullinertia]
    return spec.compile()


def build_model(
    params: ParamSet | None = None,
    *,
    timestep: float = 0.002,
    integrator: str = "implicitfast",
    contacts: bool = False,
    scene: bool = False,
    payload_kg: float = 0.0,
    mass_scale: dict[str, float] | None = None,
) -> mujoco.MjModel:
    """Return a fresh MjModel with ``params`` applied. Never mutates cached state."""
    key = tuple(sorted(mass_scale.items())) if mass_scale else None
    m = copy.copy(_compiled(scene, float(payload_kg), key))
    m.opt.timestep = timestep
    m.opt.integrator = INTEGRATORS[integrator]
    if not contacts:
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    if params is not None:
        apply_params(m, params)
    return m


def joint_dofs(m: mujoco.MjModel, joints=ARM_JOINTS) -> np.ndarray:
    return np.array([m.jnt_dofadr[m.joint(j).id] for j in joints])


def joint_qposadr(m: mujoco.MjModel, joints=ARM_JOINTS) -> np.ndarray:
    return np.array([m.jnt_qposadr[m.joint(j).id] for j in joints])


def actuator_ids(m: mujoco.MjModel, joints=ARM_JOINTS) -> np.ndarray:
    return np.array([m.actuator(j).id for j in joints])


def apply_params(m: mujoco.MjModel, p: ParamSet) -> None:
    """Write a ParamSet into MjModel fields (in place).

    MuJoCo position actuator: force = kp*(ctrl - q) - kv*qdot, i.e. gainprm[0]=kp,
    biasprm[1]=-kp, biasprm[2]=-kv; saturated to forcerange.
    """
    dof = joint_dofs(m)
    act = actuator_ids(m)
    m.actuator_gainprm[act, 0] = p.kp
    m.actuator_biasprm[act, 1] = -p.kp
    m.actuator_biasprm[act, 2] = -p.kv
    m.actuator_forcerange[act, 0] = -p.tau_max
    m.actuator_forcerange[act, 1] = p.tau_max
    m.actuator_forcelimited[act] = 1
    m.dof_damping[dof] = p.damping
    m.dof_frictionloss[dof] = p.frictionloss
    m.dof_armature[dof] = p.armature


def read_params(m: mujoco.MjModel) -> ParamSet:
    """Inverse of apply_params (offsets/delay are not model fields and read as zero)."""
    dof = joint_dofs(m)
    act = actuator_ids(m)
    return ParamSet(
        kp=m.actuator_gainprm[act, 0].copy(), kv=-m.actuator_biasprm[act, 2].copy(),
        damping=m.dof_damping[dof].copy(), frictionloss=m.dof_frictionloss[dof].copy(),
        armature=m.dof_armature[dof].copy(), tau_max=m.actuator_forcerange[act, 1].copy(),
        q0_offset=np.zeros(len(ARM_JOINTS)), delay_s=0.0,
    )


def joint_limits(m: mujoco.MjModel, joints=ARM_JOINTS) -> np.ndarray:
    return np.array([m.jnt_range[m.joint(j).id] for j in joints])


class Kinematics:
    """Forward kinematics / Jacobian / damped-least-squares IK for the EE site."""

    def __init__(self, payload_kg: float = 0.0):
        self.m = build_model(None, payload_kg=payload_kg)
        self.d = mujoco.MjData(self.m)
        self.qadr = joint_qposadr(self.m)
        self.dof = joint_dofs(self.m)
        self.site = self.m.site(EE_SITE).id
        self.lim = joint_limits(self.m)

    def fk(self, q_arm: np.ndarray) -> np.ndarray:
        q_arm = np.atleast_2d(q_arm)
        out = np.empty((len(q_arm), 3))
        for i, q in enumerate(q_arm):
            self.d.qpos[:] = 0
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            out[i] = self.d.site_xpos[self.site]
        return out

    def fk_pose(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[:] = 0
        self.d.qpos[self.qadr] = q_arm
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, target: np.ndarray, q_init: np.ndarray, iters: int = 200, damping: float = 1e-3,
           tol: float = 1e-5, inset: float = np.deg2rad(5.0), joints_mask: np.ndarray | None = None
           ) -> tuple[np.ndarray, bool]:
        """Position-only damped least-squares IK. Returns (q, converged)."""
        q = q_init.copy()
        jacp = np.zeros((3, self.m.nv))
        lo, hi = self.lim[:, 0] + inset, self.lim[:, 1] - inset
        mask = np.ones(len(q), bool) if joints_mask is None else joints_mask
        for _ in range(iters):
            self.d.qpos[:] = 0
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            err = target - self.d.site_xpos[self.site]
            if np.linalg.norm(err) < tol:
                return q, True
            mujoco.mj_jacSite(self.m, self.d, jacp, None, self.site)
            J = jacp[:, self.dof][:, mask]
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), err)
            q[mask] = np.clip(q[mask] + dq, lo[mask], hi[mask])
        return q, False



def export_mjcf(p: ParamSet, path: str | Path, comment: str = "") -> Path:
    """Write a patched MJCF with per-joint identified values (next to the pinned assets so mesh
    paths resolve). Offsets/delay are not MJCF quantities and go in the YAML only."""
    spec = load_spec(False)
    for i, j in enumerate(ARM_JOINTS):
        jt = spec.joint(j)
        jt.damping = [float(p.damping[i]), 0.0, 0.0]  # MuJoCo 4: [linear, polynomial terms]
        jt.frictionloss = float(p.frictionloss[i])
        jt.armature = float(p.armature[i])
        a = spec.actuator(j)
        a.gainprm[0] = float(p.kp[i])
        a.biasprm[1] = -float(p.kp[i])
        a.biasprm[2] = -float(p.kv[i])
        a.forcerange = [-float(p.tau_max[i]), float(p.tau_max[i])]
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    xml = spec.to_xml()
    if comment:
        xml = xml.replace("<mujoco", f"<!-- {comment} -->\n<mujoco", 1)
    path = Path(path)
    path.write_text(xml)
    return path
