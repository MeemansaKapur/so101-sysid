"""Excitation trajectory families (commanded arm positions at the bus rate).

Every generator returns a *spec* dict: ``{"name", "family", "u": (n,5) rad, "ug": (n,), ...}``.
Specs are pure functions of their arguments + seed, so the same spec drives the sim safety
check, the hardware run and the truth sim.

| family       | excites                                            |
|--------------|----------------------------------------------------|
| small_steps  | delay, kp, Coulomb friction (low drive)            |
| large_steps  | tau_max (saturation), armature (accel), damping    |
| chirp        | delay (phase), armature/damping (roll-off)         |
| sweep        | Coulomb vs viscous friction (constant velocity)    |
| fourier      | all joints at once + coupling through gravity/M(q) |
| holds        | q0 offsets (with external reference), gravity sag  |
"""

from __future__ import annotations

import numpy as np

from ..params import ARM_JOINTS

PERIOD = 0.010  # s, 100 Hz bus cycle
DEG = np.pi / 180
# Reference poses (deg) chosen to be collision-free with margin and away from limits.
POSES_DEG = np.array([
    [0, -35, 35, 35, 0],
    [30, -60, 55, 25, 40],
    [-30, -15, 45, 50, -40],
])
CENTER = POSES_DEG[0] * DEG


def min_jerk(q0: np.ndarray, q1: np.ndarray, T: float) -> np.ndarray:
    n = max(int(round(T / PERIOD)), 1)
    s = np.linspace(0, 1, n + 1)[1:]
    b = 10 * s**3 - 15 * s**4 + 6 * s**5
    return q0[None] + (q1 - q0)[None] * b[:, None]


def hold(q: np.ndarray, T: float) -> np.ndarray:
    return np.tile(q, (max(int(round(T / PERIOD)), 1), 1))


def _spec(name: str, family: str, segs: list[np.ndarray], **kw) -> dict:
    u = np.vstack(segs)
    return {"name": name, "family": family, "u": u, "ug": np.zeros(len(u)), **kw}


def small_steps(joint: int, amps_deg=(1, 2, 3, 5), poses=(0, 1), hold_s=0.5, scale=1.0) -> dict:
    segs, q = [hold(CENTER, 0.5)], CENTER.copy()
    for pi in poses:
        pose = POSES_DEG[pi] * DEG
        segs.append(min_jerk(q, pose, 1.5)); q = pose.copy()
        segs.append(hold(q, 0.5))
        for a in amps_deg:
            for sgn in (+1, -1):
                qs = q.copy(); qs[joint] += sgn * a * DEG * scale
                segs += [hold(qs, hold_s), hold(q, hold_s)]
    segs.append(min_jerk(q, CENTER, 1.5)); segs.append(hold(CENTER, 0.5))
    return _spec(f"small_steps_{ARM_JOINTS[joint]}", "small_steps", segs, joint=joint)


# Positive shoulder_lift / elbow_flex moves the forearm toward the table, so those
# directions get smaller large steps (found by the safety checker, not by guessing).
LARGE_STEP_POS_DEG = {0: (15, 25, 40), 1: (10, 16, 22), 2: (10, 16, 22), 3: (15, 25, 40), 4: (15, 25, 40)}
LARGE_STEP_NEG_DEG = (15, 25, 40)


def large_steps(joint: int, hold_s=1.0, scale=1.0) -> dict:
    segs, q = [hold(CENTER, 0.5)], CENTER.copy()
    for ap, an in zip(LARGE_STEP_POS_DEG[joint], LARGE_STEP_NEG_DEG):
        for sgn, a in ((+1, ap), (-1, an)):
            qs = q.copy(); qs[joint] += sgn * a * DEG * scale
            segs += [hold(qs, hold_s), hold(q, hold_s)]
    return _spec(f"large_steps_{ARM_JOINTS[joint]}", "large_steps", segs, joint=joint)


def chirp(joint: int, amp_deg=2.5, f0=0.2, f1=5.0, T=15.0, scale=1.0) -> dict:
    n = int(round(T / PERIOD))
    t = np.arange(n) * PERIOD
    phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) / T * t**2)
    env = np.clip(t / 0.5, 0, 1) * np.clip((T - t) / 0.5, 0, 1)
    u = np.tile(CENTER, (n, 1))
    u[:, joint] += amp_deg * DEG * scale * env * np.sin(phase)
    return _spec(f"chirp_{ARM_JOINTS[joint]}", "chirp", [hold(CENTER, 0.5), u, hold(CENTER, 0.5)], joint=joint)


def sweep(joint: int, speeds_deg=(10, 20, 40, 80, 120, 160), amp_deg=25.0, accel_deg=600.0, scale=1.0) -> dict:
    """Constant-velocity triangle sweeps with accel-limited turnarounds."""
    segs, q = [hold(CENTER, 0.5)], CENTER.copy()
    A = amp_deg * DEG * scale
    for v in speeds_deg:
        v_r, a_r = v * DEG, accel_deg * DEG
        for target in (+A, -A, 0.0):
            x0 = q[joint] - CENTER[joint]
            dist = target - x0
            if abs(dist) < 1e-9:
                continue
            # trapezoidal velocity profile
            ta = min(v_r / a_r, np.sqrt(abs(dist) / a_r))
            vpk = a_r * ta
            tc = max(abs(dist) - a_r * ta**2, 0.0) / vpk
            T = 2 * ta + tc
            n = max(int(np.ceil(T / PERIOD)), 1)
            tt = np.linspace(PERIOD, T, n)
            s = np.where(tt < ta, 0.5 * a_r * tt**2,
                         np.where(tt < ta + tc, 0.5 * a_r * ta**2 + vpk * (tt - ta),
                                  abs(dist) - 0.5 * a_r * np.maximum(T - tt, 0) ** 2))
            seg = np.tile(q, (n, 1))
            seg[:, joint] = CENTER[joint] + x0 + np.sign(dist) * s
            segs.append(seg)
            q = seg[-1].copy()
            segs.append(hold(q, 0.2))
    segs.append(hold(CENTER, 0.5))
    return _spec(f"sweep_{ARM_JOINTS[joint]}", "sweep", segs, joint=joint)


FOURIER_AMP_DEG = np.array([35, 22, 22, 30, 60])  # max deviation per joint about CENTER


def fourier_from_coeffs(coeffs: np.ndarray, f0=0.15, periods=2, ramp_s=1.0, center=CENTER) -> np.ndarray:
    """Swevers-style finite Fourier series. coeffs: (5, nh, 2) = (a, b) per joint & harmonic.
    q_j(t) = c_j + sum_l a_jl/(l w) sin(l w t) - b_jl/(l w) cos(l w t), zero-meaned and ramped in/out."""
    nh = coeffs.shape[1]
    w = 2 * np.pi * f0
    T = periods / f0
    t = np.arange(int(round(T / PERIOD))) * PERIOD
    dev = np.zeros((len(t), 5))
    for l in range(1, nh + 1):
        dev += (coeffs[:, l - 1, 0] / (l * w))[None] * np.sin(l * w * t)[:, None]
        dev -= (coeffs[:, l - 1, 1] / (l * w))[None] * np.cos(l * w * t)[:, None]
    dev -= dev.mean(0)
    env = np.clip(t / ramp_s, 0, 1) * np.clip((T - t) / ramp_s, 0, 1)
    env = env**2 * (3 - 2 * env)  # smoothstep
    return center[None] + dev * env[:, None]


def fourier(seed: int, nh=5, f0=0.15, periods=2, scale=1.0, vmax_deg=150.0) -> dict:
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(5, nh, 2)) / np.arange(1, nh + 1)[None, :, None] ** 0.5
    u = fourier_from_coeffs(c, f0, periods)
    dev = u - CENTER
    s = np.min(FOURIER_AMP_DEG * DEG * scale / np.maximum(np.abs(dev).max(0), 1e-9))
    u = CENTER + dev * s
    v = np.abs(np.diff(u, axis=0)).max() / PERIOD
    if v > vmax_deg * DEG:
        u = CENTER + (u - CENTER) * (vmax_deg * DEG / v)
    return _spec(f"fourier_s{seed}", "fourier", [hold(CENTER, 0.5), u, hold(CENTER, 0.5)], seed=seed)


def _move_time(q0, q1, vmax_deg=90.0, t_min=1.0):
    # min-jerk peak speed is 1.875*D/T
    return max(t_min, 1.875 * np.abs(q1 - q0).max() / (vmax_deg * DEG))


def static_holds(seed: int, n_poses=15, hold_s=1.5, min_ee_z=0.08) -> dict:
    from ..model import Kinematics
    kin = Kinematics()
    rng = np.random.default_rng(seed)
    box_lo = np.array([-50, -70, 15, -10, -90]) * DEG
    box_hi = np.array([50, -15, 60, 60, 90]) * DEG
    segs, q = [hold(CENTER, 0.5)], CENTER.copy()
    k = 0
    while k < n_poses:
        p = rng.uniform(box_lo, box_hi)
        if kin.fk(p)[0, 2] < min_ee_z:   # keep the gripper well above the table
            continue
        segs += [min_jerk(q, p, _move_time(q, p)), hold(p, hold_s)]
        q = p
        k += 1
    segs.append(min_jerk(q, CENTER, _move_time(q, CENTER)))
    return _spec(f"holds_s{seed}", "holds", segs, seed=seed)


def single_joint_suite(joint: int, scale: float = 1.0) -> list[dict]:
    return [small_steps(joint, scale=scale), large_steps(joint, scale=scale), chirp(joint, scale=scale),
            sweep(joint, scale=scale)]


def training_mix(kind: str = "full", fourier_seeds=(1, 2, 3), holds_seed: int = 7, scale: float = 1.0) -> list[dict]:
    """Named excitation mixes used by the Phase A grid."""
    if kind == "steps":
        return [s for j in range(5) for s in (small_steps(j, scale=scale), large_steps(j, scale=scale))]
    if kind == "chirps":
        return [chirp(j, scale=scale) for j in range(5)]
    if kind == "fourier":
        return [fourier(s, scale=scale) for s in fourier_seeds]
    if kind == "full":
        out = [s for j in range(5) for s in single_joint_suite(j, scale)]
        out += [fourier(s, scale=scale) for s in fourier_seeds]
        out.append(static_holds(holds_seed))
        return out
    raise ValueError(kind)


def duration_s(specs: list[dict]) -> float:
    return sum(len(s["u"]) for s in specs) * PERIOD


def truncate_to(specs: list[dict], seconds: float) -> list[dict]:
    """Take a budget of data by cutting the mix proportionally (keeps every family represented)."""
    total = duration_s(specs)
    if seconds >= total:
        return specs
    frac = seconds / total
    out = []
    for s in specs:
        n = max(int(len(s["u"]) * frac), 60)
        out.append({**s, "u": s["u"][:n], "ug": s["ug"][:n], "name": s["name"] + f"_cut{int(seconds)}"})
    return out
