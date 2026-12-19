"""Motor-bus abstraction. The only code in the repo that touches hardware lives in this package.

``MotorBus`` is the interface the logger uses. ``FakeBus`` implements it on top of the Phase A
truth simulator, so the whole hardware path (logging, timestamps, watchdog, canonical output) is
exercised in tests without a robot. ``FeetechBus`` (feetech.py) implements it for real STS3215s.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass

import mujoco
import numpy as np

from ..params import ARM_JOINTS
from ..truth_sim import TICK, TruthConfig, TruthSimulator


@dataclass
class Reading:
    t_ns: int                    # host monotonic clock when the read returned
    position: np.ndarray         # rad, 6 joints (5 arm + gripper), NaN for a failed read
    velocity: np.ndarray         # rad/s
    load: np.ndarray             # per-mille of max torque (servo register)
    temperature: np.ndarray      # degC
    voltage: float               # V
    seq: int


class MotorBus(abc.ABC):
    joints = list(ARM_JOINTS) + ["gripper"]

    @abc.abstractmethod
    def connect(self) -> None: ...

    @abc.abstractmethod
    def disconnect(self) -> None: ...

    @abc.abstractmethod
    def set_torque(self, enabled: bool) -> None: ...

    @abc.abstractmethod
    def read(self) -> Reading: ...

    @abc.abstractmethod
    def write_goal(self, q: np.ndarray) -> int:
        """Write goal positions (rad, 6 joints). Returns the host timestamp [ns] of the write."""

    def now_ns(self) -> int:  # overridden by FakeBus (virtual clock)
        import time
        return time.monotonic_ns()


class FakeBus(MotorBus):
    """Truth-sim-backed bus with a virtual clock. Each ``read`` advances physics to 'now'.

    ``cycle_ns`` is the simulated cost of one read+write cycle (sets the achievable loop rate);
    ``fail_prob`` the probability that a read returns NaN (dropped packet).
    """

    def __init__(self, cfg: TruthConfig, seed: int = 0, cycle_ns: int = 10_000_000, fail_prob: float = 0.0,
                 q_start: np.ndarray | None = None):
        self.sim = TruthSimulator(cfg, seed=seed)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.cycle_ns = cycle_ns
        self.fail_prob = fail_prob
        self.q_start = q_start
        self.t_ns = 0
        self.seq = 0
        self.torque = False
        self.pending: list[tuple[float, np.ndarray]] = []
        self.connected = False

    def connect(self) -> None:
        m = self.sim.m
        self.d = mujoco.MjData(m)
        q0 = np.zeros(5) if self.q_start is None else self.q_start
        p = self.cfg.params
        self.target = q0 - p.q0_offset
        self.gtarget = 0.0
        bl = self.cfg.servo_mode == "explicit" and self.cfg.backlash_half_play > 0
        if bl:
            self.d.qpos[self.sim.motor_qadr] = self.target
        else:
            self.d.qpos[self.sim.q_out_adr] = self.target
        mujoco.mj_forward(m, self.d)
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def set_torque(self, enabled: bool) -> None:
        self.torque = enabled

    def now_ns(self) -> int:
        return self.t_ns

    def _out(self) -> tuple[np.ndarray, np.ndarray]:
        q = self.d.qpos[self.sim.q_out_adr].copy()
        v = self.d.qvel[self.sim.v_out_adr].copy()
        if self.cfg.servo_mode == "explicit" and self.cfg.backlash_half_play > 0:
            q += self.d.qpos[self.sim.motor_qadr]
            v += self.d.qvel[self.sim.motor_vadr]
        return q, v

    def _advance(self, t_end_s: float) -> None:
        m, d, p = self.sim.m, self.d, self.cfg.params
        while d.time < t_end_s - 1e-12:
            while self.pending and self.pending[0][0] <= d.time:
                _, g = self.pending.pop(0)
                self.target = g[:5] - p.q0_offset
                self.gtarget = g[5]
            q, v = self._out()
            if self.cfg.servo_mode == "explicit":
                err = self.target - q
                if self.cfg.deadband_rad > 0:
                    err = np.where(np.abs(err) < self.cfg.deadband_rad, 0.0, err)
                tau = np.clip(p.kp * err - p.kv * v, -p.tau_max, p.tau_max) if self.torque else np.zeros(5)
                d.ctrl[self.sim.arm_act] = tau
            else:
                d.ctrl[self.sim.arm_act] = self.target if self.torque else q
            d.ctrl[self.sim.grip_act] = self.gtarget
            mujoco.mj_step(m, d)

    def read(self) -> Reading:
        self.t_ns += self.cycle_ns // 2
        self._advance(self.t_ns * 1e-9)
        q, v = self._out()
        p = self.cfg.params
        meas = q + p.q0_offset + self.rng.normal(0, self.cfg.noise_std, 5)
        meas = np.round(meas / TICK) * TICK if self.cfg.quantize else meas
        if self.rng.random() < self.fail_prob:
            meas = np.full(5, np.nan)
        pos = np.concatenate([meas, [self.d.qpos[self.sim.grip_qadr]]])
        self.seq += 1
        return Reading(self.t_ns, pos, np.concatenate([v, [0.0]]), np.zeros(6), np.full(6, 35.0), 12.0, self.seq)

    def write_goal(self, q: np.ndarray) -> int:
        self.t_ns += self.cycle_ns - self.cycle_ns // 2
        t = self.t_ns * 1e-9 + self.cfg.params.delay_s
        self.pending.append((t, np.asarray(q, float).copy()))
        return self.t_ns
