"""Canonical trajectory format + pre-fit validators.

The context calls for Project 1's ``robo-harmonize`` canonical format. That repository is not part
of this workspace, so this module implements a compatible subset: one Parquet file per episode
with the canonical ``state`` / ``action`` columns plus SO-101 extras, and a JSON sidecar with
episode metadata. The embodiment registry entry for ``so101`` lives in ``EMBODIMENT``.

Validators run before any fit (bad data in, bad parameters out):

* V-TIME-01  timestamps strictly increasing
* V-TIME-02  no gaps > 2.5x the median cycle
* V-LIM-01   state/action inside the joint limits (+ margin)
* V-NAN-01   fraction of dropped reads below threshold
* V-FRAME-01 action->state lookahead (half-max onset of the cross-correlation); first guess for delay
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Trajectory
from .params import ARM_JOINTS

EMBODIMENT = {
    "name": "so101",
    "dof": 6,
    "joints": list(ARM_JOINTS) + ["gripper"],
    "state_units": "rad",
    "action_units": "rad (goal position)",
    "control_mode": "position",
    "nominal_rate_hz": 100,
    "limits_rad": {  # from the pinned MJCF
        "shoulder_pan": [-1.91986, 1.91986], "shoulder_lift": [-1.7453293, 1.7453293],
        "elbow_flex": [-1.69, 1.69], "wrist_flex": [-1.658063, 1.658063],
        "wrist_roll": [-2.7438473, 2.8412063], "gripper": [-0.174533, 1.7453292],
    },
}
SCHEMA_VERSION = "robo-harmonize/0.1-compatible"


def to_frame(tr: Trajectory) -> pd.DataFrame:
    cols = {"timestamp": tr.t, "frame_index": np.arange(tr.n)}
    for j, jn in enumerate(ARM_JOINTS):
        cols[f"state.{jn}"] = tr.q[:, j]
        cols[f"action.{jn}"] = tr.u[:, j]
    cols["state.gripper"] = tr.qg
    cols["action.gripper"] = tr.ug
    for k, v in tr.extras.items():
        v = np.asarray(v)
        if v.ndim == 1:
            cols[k] = v
        else:
            for j, jn in enumerate(ARM_JOINTS[: v.shape[1]]):
                cols[f"{k}.{jn}"] = v[:, j]
    return pd.DataFrame(cols)


def write(tr: Trajectory, root: str | Path) -> Path:
    root = Path(root)
    d = root / tr.session_id
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{tr.name}.parquet"
    to_frame(tr).to_parquet(f, index=False)
    meta = {"schema": SCHEMA_VERSION, "embodiment": "so101", "name": tr.name, "trajectory_family": tr.family,
            "session_id": tr.session_id, "amplitude_level": tr.amplitude_level, "payload_kg": tr.payload_kg,
            "meta": {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in tr.meta.items()}}
    f.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return f


def read(path: str | Path) -> Trajectory:
    path = Path(path)
    df = pd.read_parquet(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    q = np.stack([df[f"state.{j}"].to_numpy() for j in ARM_JOINTS], 1)
    u = np.stack([df[f"action.{j}"].to_numpy() for j in ARM_JOINTS], 1)
    extras: dict = {}
    for k in ("velocity", "load"):
        if f"{k}.{ARM_JOINTS[0]}" in df:
            extras[k] = np.stack([df[f"{k}.{j}"].to_numpy() for j in ARM_JOINTS], 1)
    for k in ("temperature", "voltage"):
        if k in df:
            extras[k] = df[k].to_numpy()
    return Trajectory(meta["name"], meta["trajectory_family"], df["timestamp"].to_numpy(), u, q,
                      df["action.gripper"].to_numpy(), df["state.gripper"].to_numpy(), meta["session_id"],
                      meta["amplitude_level"], meta["payload_kg"], extras, meta.get("meta", {}))


def read_session(root: str | Path, session: str) -> list[Trajectory]:
    return [read(f) for f in sorted((Path(root) / session).glob("*.parquet"))]


# ------------------------------------------------------------------------------ validators
@dataclass
class ValidationReport:
    name: str
    passed: bool
    checks: dict = field(default_factory=dict)
    lookahead_s: float | None = None


def validate(tr: Trajectory, limit_margin: float = np.deg2rad(2.0), max_nan_frac: float = 0.02,
             gap_factor: float = 2.5) -> ValidationReport:
    checks = {}
    dt = np.diff(tr.t)
    checks["V-TIME-01 monotonic"] = bool((dt > 0).all())
    med = float(np.median(dt))
    checks["V-TIME-02 gaps"] = bool((dt < gap_factor * med).all())
    lim = np.array([EMBODIMENT["limits_rad"][j] for j in ARM_JOINTS])
    q = tr.q[np.isfinite(tr.q).all(1)]
    checks["V-LIM-01 limits"] = bool(((q >= lim[:, 0] - limit_margin) & (q <= lim[:, 1] + limit_margin)).all()
                                     and ((tr.u >= lim[:, 0]) & (tr.u <= lim[:, 1])).all())
    nan_frac = float((~np.isfinite(tr.q)).any(1).mean())
    checks["V-NAN-01 dropped reads"] = nan_frac <= max_nan_frac
    # V-FRAME-01: action -> state lookahead on the most-excited joint
    j = int(np.argmax(np.ptp(tr.u, axis=0)))
    a, s = np.gradient(tr.u[:, j]), np.gradient(tr.q_filled()[:, j])
    a, s = a - a.mean(), s - s.mean()
    lags = np.arange(0, 30)
    c = np.array([a[: len(a) - L] @ s[L:] for L in lags])
    # onset (first lag reaching half the peak), not the peak: on large steps the velocity response is a
    # ~150 ms pulse, so the peak measures servo response time while the onset tracks transport delay
    look = float(lags[int(np.argmax(c >= 0.5 * c.max()))] * med)
    checks["V-FRAME-01 lookahead<100ms"] = look < 0.1
    return ValidationReport(tr.name, all(checks.values()), checks, look)


def validate_all(trajs: list[Trajectory]) -> tuple[bool, list[ValidationReport]]:
    reps = [validate(t) for t in trajs]
    return all(r.passed for r in reps), reps
