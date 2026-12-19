"""Windowed (multiple-shooting) replay of logged commands in MuJoCo.

Control interface: the servo receives a new goal at each logged command timestamp and
holds it (zero-order hold); it acts after a latency ``delay_s``. Over one simulator step
[t, t+dt) the applied control is the exact time-average of the delayed ZOH signal. For a
delay that is a multiple of dt that is plain ZOH; for any other delay it makes the
simulated output a continuous function of ``delay_s``, so finite differences give a
usable derivative instead of a staircase.

Encoder zero offsets: q_measured = q_true + q0_offset. The servo closes its loop on the
measured angle, so in the true (model) frame the target is ``u - q0_offset`` and the
prediction of the measurement is ``q_sim + q0_offset``.

Sub-step delays: averaging a step's control does *not* behave like a time shift for a
saturating servo (a half-blended target still saturates), which makes the cost a 2 ms
staircase in the delay. So each window's simulation grid is shifted by phi = delay mod dt:
every delayed command switch then lands exactly on a step boundary (exact for a regular
bus clock; timestamp jitter leaves a small blended remainder). The initial state is
extrapolated by phi with the measured velocity and samples are read off the shifted grid.

All windows of a problem have the same number of steps so they run as one batch through
``mujoco.rollout`` (C++ thread pool, one MjData per thread).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import mujoco
import numpy as np
from mujoco import rollout as mj_rollout

from .data import Trajectory
from .model import GRIPPER_HOLD, build_model, joint_dofs, joint_qposadr
from .params import ALL_JOINTS, ARM_JOINTS, ParamSet

NTHREAD = max(1, min(int(os.environ.get("SYSID_THREADS", os.cpu_count() or 4)), 16))
STATE_SPEC = mujoco.mjtState.mjSTATE_FULLPHYSICS
# Identifier timestep 0.5 ms. 2 ms passes the RMS convergence criterion but has 0.3 deg worst-case error,
# and quantises torque-saturation switching to the step grid, which made finite-difference gradients
# inconsistent and stalled the solver. See reports/timestep_convergence.md and DECISIONS.md D-07.
SIM_DT = 0.0005


def zoh_integral(t_cmd: np.ndarray, u: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """Integral from t_cmd[0] to t_query of the ZOH signal u (held before t_cmd[0] and after the end)."""
    dtk = np.diff(t_cmd)
    U = np.vstack([np.zeros((1, u.shape[1])), np.cumsum(u[:-1] * dtk[:, None], axis=0)])
    out = np.empty((len(t_query), u.shape[1]))
    tq = np.asarray(t_query, float)
    before = tq < t_cmd[0]
    after = tq >= t_cmd[-1]
    mid = ~(before | after)
    if mid.any():
        k = np.searchsorted(t_cmd, tq[mid], side="right") - 1
        out[mid] = U[k] + u[k] * (tq[mid] - t_cmd[k])[:, None]
    if before.any():
        out[before] = u[0] * (tq[before] - t_cmd[0])[:, None]
    if after.any():
        out[after] = U[-1] + u[-1] * (tq[after] - t_cmd[-1])[:, None]
    return out


def step_controls(t_cmd: np.ndarray, u: np.ndarray, t0: float, nstep: int, dt: float, delay: float) -> np.ndarray:
    """Interval-averaged delayed ZOH controls for steps [t0+i*dt, t0+(i+1)*dt), i < nstep."""
    edges = t0 + dt * np.arange(nstep + 1) - delay
    U = zoh_integral(t_cmd, u, edges)
    return np.diff(U, axis=0) / dt


@dataclass
class _Window:
    traj: int
    k0: int
    k1: int  # inclusive last sample


class WindowedProblem:
    """Fixed set of windows over a list of trajectories; predicts measured arm positions."""

    def __init__(self, trajs: list[Trajectory], window_s: float = 1.5, dt: float = SIM_DT,
                 burn_in: int = 3, integrator: str = "implicitfast", free_rollout: bool = False):
        self.trajs = trajs
        self.dt = dt
        self.integrator = integrator
        self.burn_in = 0 if free_rollout else burn_in
        self.windows: list[_Window] = []
        for ti, tr in enumerate(trajs):
            if free_rollout:
                self.windows.append(_Window(ti, 0, tr.n - 1))
                continue
            per = float(np.median(np.diff(tr.t)))
            L = max(int(round(window_s / per)), self.burn_in + 2)
            k = 0
            while k + L <= tr.n - 1:
                self.windows.append(_Window(ti, k, k + L))
                k += L
            if tr.n - 1 - k >= self.burn_in + 2:  # tail window, kept if long enough
                self.windows.append(_Window(ti, k, tr.n - 1))
        dur = max(trajs[w.traj].t[w.k1] - trajs[w.traj].t[w.k0] for w in self.windows)
        self.nstep = int(np.ceil(dur / dt + 1e-9)) + 2  # +1 spare step for the phase shift
        self.nwin = len(self.windows)

        # payload variants -> one compiled model each
        self.payloads = sorted({float(tr.payload_kg) for tr in trajs})
        if len(self.payloads) > 1:  # mujoco.rollout needs one model size signature per batch
            raise ValueError("one WindowedProblem per payload variant (models must share a layout)")
        self._probe = build_model(None, payload_kg=self.payloads[0])
        self.qadr = joint_qposadr(self._probe, ALL_JOINTS)
        self.vadr = joint_dofs(self._probe, ALL_JOINTS)
        self.nstate = mujoco.mj_stateSize(self._probe, STATE_SPEC)
        self.datas = [mujoco.MjData(self._probe) for _ in range(NTHREAD)]

        # gather indices: which state rows give each scored sample, with linear time interpolation
        rows_w, taus, ys, masks = [], [], [], []
        self.win_slices = []
        start = 0
        qd_cache = {ti: tr.qdot_sg() for ti, tr in enumerate(trajs)}
        self.q_init = np.empty((self.nwin, len(ALL_JOINTS)))
        self.v_init = np.empty((self.nwin, len(ALL_JOINTS)))
        for wi, w in enumerate(self.windows):
            tr = trajs[w.traj]
            qf = tr.q_filled()
            self.q_init[wi, :5] = qf[w.k0]
            self.q_init[wi, 5] = tr.qg[w.k0] if np.isfinite(tr.qg[w.k0]) else tr.ug[w.k0]
            self.v_init[wi, :5] = qd_cache[w.traj][w.k0]
            self.v_init[wi, 5] = 0.0
            ks = np.arange(w.k0 + 1 + self.burn_in, w.k1 + 1)
            rows_w.append(np.full(len(ks), wi))
            taus.append(tr.t[ks] - tr.t[w.k0])
            y = tr.q[ks]
            ys.append(y)
            masks.append(np.isfinite(y))
            self.win_slices.append(slice(start, start + len(ks)))
            start += len(ks)
        self.g_w = np.concatenate(rows_w)
        self.g_tau = np.concatenate(taus)  # sample time relative to its window start
        self.y = np.concatenate(ys)              # (nsamp, 5) measured
        self.mask = np.concatenate(masks)        # (nsamp, 5)
        self.nsamp = len(self.y)
        self.sample_traj = np.array([self.windows[w].traj for w in self.g_w])

    # ------------------------------------------------------------------ batch assembly
    def _models(self, p: ParamSet) -> dict[float, mujoco.MjModel]:
        return {pl: build_model(p, timestep=self.dt, integrator=self.integrator, payload_kg=pl)
                for pl in self.payloads}

    def phase(self, delay: float) -> float:
        return float(np.mod(delay, self.dt))

    def _delayed_controls(self, delay: float) -> np.ndarray:
        """(nwin, nstep, 6) controls in the encoder frame for one delay value (cached)."""
        key = round(float(delay), 12)
        phi = self.phase(delay)
        cache = self.__dict__.setdefault("_ctrl_cache", {})
        if key not in cache:
            if len(cache) > 4:
                cache.pop(next(iter(cache)))
            ctrl = np.zeros((self.nwin, self.nstep, len(ALL_JOINTS)))
            for wi, w in enumerate(self.windows):
                tr = self.trajs[w.traj]
                t0 = tr.t[w.k0] + phi
                ctrl[wi, :, :5] = step_controls(tr.t, tr.u, t0, self.nstep, self.dt, delay)
                ctrl[wi, :, 5] = step_controls(tr.t, tr.ug[:, None], t0, self.nstep, self.dt, delay)[:, 0]
            cache[key] = ctrl
        return cache[key]

    def _initial_states(self, offset: np.ndarray, phi: float = 0.0) -> np.ndarray:
        key = tuple(np.round(offset, 15)) + (round(phi, 12),)
        cache = self.__dict__.setdefault("_init_cache", {})
        if key not in cache:
            if len(cache) > 8:
                cache.pop(next(iter(cache)))
            init = np.zeros((self.nwin, self.nstate))
            d, m0 = self.datas[0], self._probe
            for wi in range(self.nwin):
                mujoco.mj_resetData(m0, d)
                d.qpos[self.qadr] = self.q_init[wi] + self.v_init[wi] * phi
                d.qpos[self.qadr[:5]] -= offset
                d.qvel[self.vadr] = self.v_init[wi]
                d.time = 0.0
                mujoco.mj_getState(m0, d, init[wi], STATE_SPEC)
            cache[key] = init
        return cache[key]

    def _batch_inputs(self, p: ParamSet, win_idx: np.ndarray):
        models = self._models(p)
        mlist = [models[float(self.trajs[self.windows[w].traj].payload_kg)] for w in win_idx]
        init = self._initial_states(p.q0_offset, self.phase(p.delay_s))[win_idx]
        ctrl = self._delayed_controls(p.delay_s)[win_idx].copy()
        ctrl[:, :, :5] -= p.q0_offset
        return mlist, init, ctrl

    def _gather(self, states: np.ndarray, p: ParamSet, win_offset: np.ndarray) -> np.ndarray:
        qa = states[:, :, 1 + self.qadr[:5]]  # time is element 0 of the full-physics state
        rows = win_offset[self.g_w]
        f = (self.g_tau - self.phase(p.delay_s)) / self.dt - 1.0  # state row i is time t0+phi+(i+1)dt
        f = np.clip(f, 0.0, self.nstep - 1 - 1e-9)
        i0 = np.minimum(np.floor(f).astype(int), self.nstep - 2)
        w = (f - i0)[:, None]
        a = qa[rows, i0]
        b = qa[rows, i0 + 1]
        return a + (b - a) * w + p.q0_offset

    def predict_many(self, plist: list[ParamSet], max_batch: int = 6000) -> list[np.ndarray]:
        """Predicted measurements (nsamp, 5) for each ParamSet; batches as many as memory allows."""
        out: list[np.ndarray] = []
        per_chunk = max(1, max_batch // self.nwin)
        allw = np.arange(self.nwin)
        for c0 in range(0, len(plist), per_chunk):
            chunk = plist[c0:c0 + per_chunk]
            ms, inits, ctrls = [], [], []
            for p in chunk:
                mlist, init, ctrl = self._batch_inputs(p, allw)
                ms += mlist
                inits.append(init)
                ctrls.append(ctrl)
            states, _ = mj_rollout.rollout(ms, self.datas, np.vstack(inits), np.concatenate(ctrls),
                                           persistent_pool=True)
            for k, p in enumerate(chunk):
                out.append(self._gather(states[k * self.nwin:(k + 1) * self.nwin], p, allw))
        return out

    def predict(self, p: ParamSet) -> np.ndarray:
        return self.predict_many([p])[0]


def free_replay(traj: Trajectory, p: ParamSet, dt: float = SIM_DT, integrator: str = "implicitfast") -> np.ndarray:
    """Open-loop replay of a whole trajectory from its first measured state. Returns (n, 5)
    predicted measurements; row 0 is the initial state."""
    prob = WindowedProblem([traj], dt=dt, integrator=integrator, free_rollout=True)
    pred = prob.predict(p)
    q0 = traj.q_filled()[0:1]
    return np.vstack([q0, pred])


def free_replay_many(trajs: list[Trajectory], p: ParamSet, dt: float = SIM_DT) -> list[np.ndarray]:
    return [free_replay(tr, p, dt) for tr in trajs]


__all__ = ["WindowedProblem", "free_replay", "free_replay_many", "step_controls", "zoh_integral", "ARM_JOINTS",
           "GRIPPER_HOLD"]
