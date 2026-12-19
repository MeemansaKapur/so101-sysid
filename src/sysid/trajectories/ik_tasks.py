"""Held-out, task-like validation motions: pick-and-place Cartesian paths through IK.

They look nothing like the sinusoids and steps used for fitting, which is the point:
fitting and testing on the same family proves memorisation, not fidelity.
"""

from __future__ import annotations

import numpy as np

from ..model import Kinematics
from .generators import CENTER, PERIOD

GRIP_OPEN, GRIP_CLOSED = 0.9, 0.05
_KIN: Kinematics | None = None


def _kin() -> Kinematics:
    global _KIN
    if _KIN is None:
        _KIN = Kinematics()
    return _KIN


def _mj_s(n: int) -> np.ndarray:
    s = np.linspace(0, 1, n + 1)[1:]
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def pick_place(seed: int, speed: float = 1.0, table_z: float = 0.035, hover: float = 0.07) -> dict:
    """One pick-and-place: home -> above A -> A (close) -> lift -> above B -> B (open) -> lift -> home.
    ``speed`` > 1 is faster (segment times divided by speed)."""
    rng = np.random.default_rng(seed)
    kin = _kin()

    def sample_pt():
        r = rng.uniform(0.17, 0.30)
        a = rng.uniform(-0.6, 0.6)
        return np.array([r * np.cos(a), r * np.sin(a), table_z])

    A, B = sample_pt(), sample_pt()
    while np.linalg.norm(A - B) < 0.08:
        B = sample_pt()
    home_x = kin.fk(CENTER)[0]
    up = np.array([0, 0, hover])
    # (cartesian target, segment time at speed 1, gripper command during/after segment)
    plan = [(A + up, 1.6, GRIP_OPEN), (A, 0.8, GRIP_OPEN), (A, 0.5, GRIP_CLOSED), (A + up, 0.8, GRIP_CLOSED),
            (B + up, 1.6, GRIP_CLOSED), (B, 0.8, GRIP_CLOSED), (B, 0.5, GRIP_OPEN), (B + up, 0.8, GRIP_OPEN),
            (home_x, 1.6, GRIP_OPEN)]
    q = CENTER.copy()
    x = home_x.copy()
    us, ugs = [np.tile(q, (50, 1))], [np.full(50, GRIP_OPEN)]
    for target, T, g in plan:
        n = max(int(round(T / speed / PERIOD)), 2)
        for s in _mj_s(n):
            xs = x + (target - x) * s
            q, ok = kin.ik(xs, q, iters=60)
            us.append(q[None].copy())
            ugs.append(np.array([g]))
        x = target.copy()
        if not ok:
            raise RuntimeError(f"IK failed for pick_place seed={seed}")
    us.append(np.tile(q, (50, 1)))
    ugs.append(np.full(50, GRIP_OPEN))
    u = np.vstack(us)
    return {"name": f"pickplace_s{seed}_v{speed:g}", "family": "task", "u": u, "ug": np.concatenate(ugs),
            "seed": seed, "speed": speed, "A": A.tolist(), "B": B.tolist()}


def task_suite(seeds=(101, 102, 103), speeds=(0.6, 1.0, 1.6)) -> list[dict]:
    return [pick_place(s, v) for s in seeds for v in speeds]
