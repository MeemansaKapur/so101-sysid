"""In-memory container for one logged trajectory (real or truth-sim)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import savgol_filter

from .params import N_ARM


@dataclass
class Trajectory:
    """One logged run at the bus cycle rate.

    ``t``      cycle timestamps [s] (host monotonic clock at read return)
    ``u``      commanded arm joint positions, encoder frame [rad], written right after read k
    ``q``      measured arm joint positions, encoder frame [rad], NaN where a read was dropped
    ``ug/qg``  gripper command / measurement [rad]
    """

    name: str
    family: str
    t: np.ndarray
    u: np.ndarray
    q: np.ndarray
    ug: np.ndarray | None = None
    qg: np.ndarray | None = None
    session_id: str = "S0"
    amplitude_level: float = 1.0
    payload_kg: float = 0.0
    extras: dict = field(default_factory=dict)   # velocity, load, temperature, voltage, ...
    meta: dict = field(default_factory=dict)     # e.g. {"joint": 2} for single-joint excitations

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, float)
        self.u = np.asarray(self.u, float).reshape(len(self.t), N_ARM)
        self.q = np.asarray(self.q, float).reshape(len(self.t), N_ARM)
        if self.ug is None:
            self.ug = np.zeros(len(self.t))
        if self.qg is None:
            self.qg = np.asarray(self.ug, float).copy()

    @property
    def n(self) -> int:
        return len(self.t)

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])

    def q_filled(self) -> np.ndarray:
        """Measured positions with dropped reads linearly interpolated (for derivatives only)."""
        q = self.q.copy()
        for j in range(q.shape[1]):
            bad = ~np.isfinite(q[:, j])
            if bad.any() and (~bad).any():
                q[bad, j] = np.interp(self.t[bad], self.t[~bad], q[~bad, j])
        return q

    def qdot_sg(self, window: int = 5, poly: int = 2) -> np.ndarray:
        """Savitzky-Golay velocity estimate (used only to reset window initial states)."""
        q = self.q_filled()
        dt = float(np.median(np.diff(self.t)))
        w = min(window, (len(q) // 2) * 2 - 1)
        return savgol_filter(q, w, poly, deriv=1, delta=dt, axis=0)

    def slice(self, k0: int, k1: int, name: str | None = None) -> "Trajectory":
        return Trajectory(
            name or f"{self.name}[{k0}:{k1}]", self.family, self.t[k0:k1], self.u[k0:k1], self.q[k0:k1],
            self.ug[k0:k1], self.qg[k0:k1], self.session_id, self.amplitude_level, self.payload_kg,
            {k: v[k0:k1] for k, v in self.extras.items() if isinstance(v, np.ndarray) and len(v) == self.n},
            dict(self.meta),
        )
