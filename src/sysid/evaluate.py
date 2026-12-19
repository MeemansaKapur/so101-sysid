"""Held-out evaluation: open-loop replay of whole trajectories (not windows).

Metrics per trajectory and joint: RMSE, normalised RMSE (RMSE / std of the measured signal),
p95 and max abs error, tracking lag (cross-correlation peak of sim vs measured velocity), and
end-effector error in mm. EE error is computed two ways:

* ``ee_*_mm``      sim vs measured, both mapped through the *model's* offsets (what the model
                   thinks the gap is; the only option on hardware without a camera);
* ``ee_ref_*_mm``  sim vs an external reference (ground-truth FK in Phase A, the camera on
                   hardware). This one also exposes calibration error, so it is the honest one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal

from .data import Trajectory
from .model import Kinematics
from .params import ARM_JOINTS, ParamSet
from .rollout import free_replay

_KIN: dict[float, Kinematics] = {}


def kin(payload: float = 0.0) -> Kinematics:
    if payload not in _KIN:
        _KIN[payload] = Kinematics()
    return _KIN[payload]


def lag_ms(meas: np.ndarray, pred: np.ndarray, dt: float, max_lag: int = 15) -> float:
    """Positive = simulation lags the measurement."""
    a = np.gradient(meas); b = np.gradient(pred)
    a = a - a.mean(); b = b - b.mean()
    if a @ a < 1e-12 or b @ b < 1e-12:
        return float("nan")
    lags = np.arange(-max_lag, max_lag + 1)
    c = np.array([a[max(0, -L):len(a) - max(0, L)] @ b[max(0, L):len(b) - max(0, -L)] for L in lags])
    i = int(np.argmax(c))
    if 0 < i < len(c) - 1:
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        off = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    else:
        off = 0.0
    return float((lags[i] + off) * dt * 1e3)


def trajectory_metrics(tr: Trajectory, p: ParamSet, model_name: str, ref_offset: np.ndarray | None = None,
                       pred: np.ndarray | None = None) -> tuple[list[dict], np.ndarray]:
    pred = free_replay(tr, p) if pred is None else pred
    err = pred - tr.q
    ok = np.isfinite(err).all(1)
    dt = float(np.median(np.diff(tr.t)))
    rows = []
    for j, jn in enumerate(ARM_JOINTS):
        e = np.rad2deg(err[ok, j])
        sd = np.rad2deg(np.nanstd(tr.q[:, j]))
        rows.append({"model": model_name, "traj": tr.name, "family": tr.family, "session": tr.session_id,
                     "payload_kg": tr.payload_kg, "joint": jn,
                     "rmse_deg": float(np.sqrt(np.mean(e**2))), "nrmse": float(np.sqrt(np.mean(e**2)) / max(sd, 1e-9)),
                     "p95_deg": float(np.percentile(np.abs(e), 95)), "max_deg": float(np.abs(e).max()),
                     "lag_ms": lag_ms(tr.q_filled()[:, j], pred[:, j], dt)})
    K = kin()
    ee_sim = K.fk(pred[ok] - p.q0_offset)
    ee_meas = K.fk(tr.q[ok] - p.q0_offset)
    d = np.linalg.norm(ee_sim - ee_meas, axis=1) * 1e3
    summary = {"model": model_name, "traj": tr.name, "family": tr.family, "session": tr.session_id,
               "payload_kg": tr.payload_kg, "joint": "EE", "ee_p50_mm": float(np.median(d)),
               "ee_p95_mm": float(np.percentile(d, 95)), "ee_max_mm": float(d.max()),
               "rmse_deg": float(np.sqrt(np.mean(np.rad2deg(err[ok]) ** 2)))}
    if ref_offset is not None:
        ee_ref = K.fk(tr.q[ok] - ref_offset)
        dr = np.linalg.norm(ee_sim - ee_ref, axis=1) * 1e3
        summary.update({"ee_ref_p50_mm": float(np.median(dr)), "ee_ref_p95_mm": float(np.percentile(dr, 95)),
                        "ee_ref_max_mm": float(dr.max())})
    rows.append(summary)
    return rows, pred


def evaluate(trajs: list[Trajectory], models: dict[str, ParamSet], ref_offset: np.ndarray | None = None
             ) -> tuple[pd.DataFrame, dict]:
    rows, preds = [], {}
    for name, p in models.items():
        for tr in trajs:
            r, pr = trajectory_metrics(tr, p, name, ref_offset)
            rows += r
            preds[(name, tr.name)] = pr
    return pd.DataFrame(rows), preds


def summarize(df: pd.DataFrame, by=("model",)) -> pd.DataFrame:
    """Aggregate: joint-space RMSE pooled over joints (root-mean of per-joint MSE), mean NRMSE, worst p95,
    EE p50/p95 (median over trajectories of the per-trajectory statistic)."""
    j = df[df.joint != "EE"]
    e = df[df.joint == "EE"]
    g = j.groupby(list(by))
    out = pd.DataFrame({
        "rmse_deg": g.rmse_deg.apply(lambda x: float(np.sqrt(np.mean(x**2)))),
        "nrmse": g.nrmse.mean(),
        "p95_deg": g.p95_deg.median(),
        "max_deg": g.max_deg.max(),
        "lag_ms": g.lag_ms.median(),
    })
    ge = e.groupby(list(by))
    out["ee_p50_mm"] = ge.ee_p50_mm.median()
    out["ee_p95_mm"] = ge.ee_p95_mm.median()
    if "ee_ref_p95_mm" in e:
        out["ee_ref_p50_mm"] = ge.ee_ref_p50_mm.median()
        out["ee_ref_p95_mm"] = ge.ee_ref_p95_mm.median()
    return out


def bode(tr: Trajectory, pred: np.ndarray, joint: int, nperseg: int = 256) -> dict:
    """Empirical frequency response command -> position (H1 estimator) for measured and simulated."""
    fs = 1.0 / float(np.median(np.diff(tr.t)))
    u = tr.u[:, joint] - tr.u[:, joint].mean()
    out = {}
    for lab, y in (("meas", tr.q_filled()[:, joint]), ("sim", pred[:, joint])):
        y = y - y.mean()
        f, Puu = signal.welch(u, fs, nperseg=nperseg)
        _, Puy = signal.csd(u, y, fs, nperseg=nperseg)
        _, Cuy = signal.coherence(u, y, fs, nperseg=nperseg)
        H = Puy / np.maximum(Puu, 1e-20)
        out[lab] = {"f": f, "mag_db": 20 * np.log10(np.abs(H) + 1e-12), "phase_deg": np.rad2deg(np.unwrap(np.angle(H))),
                    "coh": Cuy}
    return out
