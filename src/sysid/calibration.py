"""Static zero-offset calibration (kinematic, done before any dynamic fit).

At N >= 15 diverse static poses we record the servo angles and an *external* EE measurement
(an AprilTag on the gripper seen by a calibrated camera). We fit q0_offset by minimising
FK-predicted vs observed EE pose.

Two observation models:

* ``base_tag``      a second tag on the robot base, so EE poses are measured *in the base frame*;
* ``camera_only``   only the EE tag: the 6-DoF camera->base transform is unknown and fitted too.

Finding (shown by the SVD below and in reports/): with ``camera_only`` the shoulder_pan offset is
*structurally unobservable*. A pan offset is exactly a rotation of the whole arm about the base z
axis, which the unknown camera yaw absorbs. The base tag removes that symmetry.

Why separate from dynamics: an offset fitted inside the dynamic output-error fit is only seen
through gravity torque / kp, i.e. tiny steady-state errors below one encoder tick on this servo,
so it would mostly absorb gravity and friction errors instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from .model import Kinematics
from .params import ParamSet
from .truth_sim import TICK
from .trajectories.generators import DEG


@dataclass
class StaticObs:
    q_meas: np.ndarray      # (n,5) servo readings (encoder frame) averaged over the hold
    ee_pos: np.ndarray      # (n,3) observed EE position (camera frame or base frame)
    ee_rot: np.ndarray      # (n,3,3) observed EE orientation
    mode: str


def sample_static_poses(n: int, seed: int, min_ee_z: float = 0.06) -> np.ndarray:
    kin = Kinematics()
    rng = np.random.default_rng(seed)
    lo = np.array([-80, -80, 5, -60, -150]) * DEG
    hi = np.array([80, 0, 80, 80, 150]) * DEG
    out = []
    while len(out) < n:
        q = rng.uniform(lo, hi)
        if kin.fk(q)[0, 2] > min_ee_z:
            out.append(q)
    return np.array(out)


def simulate_observations(truth: ParamSet, n: int = 20, seed: int = 0, sigma_p: float = 0.001,
                          sigma_r_deg: float = 0.5, mode: str = "base_tag", hold_samples: int = 50,
                          noise_std: float = 0.5 * TICK) -> StaticObs:
    """Phase A stand-in for the camera session: true poses -> quantised servo readings + noisy tag poses."""
    rng = np.random.default_rng(30_000 + seed)
    kin = Kinematics()
    q_true = sample_static_poses(n, seed)
    reads = q_true[:, None, :] + truth.q0_offset + rng.normal(0, noise_std, (n, hold_samples, 5))
    q_meas = (np.round(reads / TICK) * TICK).mean(1)
    pos, rot = [], []
    if mode == "camera_only":
        R_cb = Rot.from_euler("xyz", [170, 5, 30], degrees=True).as_matrix()
        t_cb = np.array([0.05, -0.40, 0.55])
    else:
        R_cb, t_cb = np.eye(3), np.zeros(3)
    for q in q_true:
        p, R = kin.fk_pose(q)
        pos.append(R_cb @ p + t_cb + rng.normal(0, sigma_p, 3))
        dR = Rot.from_rotvec(rng.normal(0, np.deg2rad(sigma_r_deg), 3)).as_matrix()
        rot.append(dR @ R_cb @ R)
    return StaticObs(q_meas, np.array(pos), np.array(rot), mode)


@dataclass
class CalibResult:
    offset: np.ndarray
    se: np.ndarray
    singular_values: np.ndarray
    rms_pos_mm: float
    rms_rot_deg: float
    camera: np.ndarray | None
    mode: str


def calibrate(obs: StaticObs, sigma_p: float = 0.001, sigma_r_deg: float = 0.5) -> CalibResult:
    kin = Kinematics()
    n = len(obs.q_meas)
    cam = obs.mode == "camera_only"

    def unpack(z):
        off = z[:5] * DEG
        if cam:
            R = Rot.from_rotvec(z[5:8]).as_matrix()
            t = z[8:11]
        else:
            R, t = np.eye(3), np.zeros(3)
        return off, R, t

    def res(z):
        off, R, t = unpack(z)
        out = []
        for i in range(n):
            p, Re = kin.fk_pose(obs.q_meas[i] - off)
            out.append((R @ p + t - obs.ee_pos[i]) / sigma_p)
            dR = Rot.from_matrix(obs.ee_rot[i].T @ (R @ Re)).as_rotvec()
            out.append(dR / np.deg2rad(sigma_r_deg))
        return np.concatenate(out)

    z0 = np.zeros(11 if cam else 5)
    if cam:  # initialise camera pose by Kabsch on zero-offset FK
        P = kin.fk(obs.q_meas)
        A, B = P - P.mean(0), obs.ee_pos - obs.ee_pos.mean(0)
        U, _, Vt = np.linalg.svd(A.T @ B)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R0 = Vt.T @ D @ U.T
        z0[5:8] = Rot.from_matrix(R0).as_rotvec()
        z0[8:11] = obs.ee_pos.mean(0) - R0 @ P.mean(0)
    sol = least_squares(res, z0, method="lm", x_scale="jac")
    J = sol.jac
    sv = np.linalg.svd(J, compute_uv=False)
    dof = max(len(sol.fun) - len(z0), 1)
    s2 = float(sol.fun @ sol.fun) / dof
    cov = s2 * np.linalg.pinv(J.T @ J, rcond=1e-12)
    se = np.sqrt(np.maximum(np.diag(cov)[:5], 0)) * DEG
    # structurally unobservable directions (zero singular value) -> infinite standard error
    _, svals, Vt = np.linalg.svd(J, full_matrices=False)
    for k in np.where(svals < 1e-8 * svals.max())[0]:
        se[np.abs(Vt[k, :5]) > 0.1] = np.inf
    r = sol.fun.reshape(n, 2, 3)
    off, R, t = unpack(sol.x)
    return CalibResult(off, se, sv, float(np.sqrt(np.mean(r[:, 0] ** 2)) * sigma_p * 1e3),
                       float(np.sqrt(np.mean(r[:, 1] ** 2)) * sigma_r_deg), sol.x[5:] if cam else None, obs.mode)
