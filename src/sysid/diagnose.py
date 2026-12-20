"""Residual diagnostics for any logged trajectory (context §9.2): the sim-to-real gap, explained.

For a trajectory and a parameter set it replays the commands open-loop and asks where the
remaining error lives:

* residual vs velocity      leftover friction structure (Coulomb / Stribeck shape around v = 0)
* residual vs position      backlash / position-dependent friction (gear wear)
* residual vs temperature   thermal drift -> session-level re-fit needed?
* autocorrelation           white residuals = nothing left to model; slow decay = unmodelled dynamics
* hysteresis width          residual just after velocity reversals vs mid-stroke (backlash signature)
* spectral peak (> 5 Hz)    a narrow peak in the residual spectrum above the commanded-motion band
                            = a limit cycle the model lacks
                            (backlash / dead-zone hunting), with its frequency

Produces a one-page PNG + a JSON of the statistics. Exposed as ``sysid diagnose``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import Trajectory
from .params import ARM_JOINTS, ParamSet
from .rollout import free_replay


def _binned(x: np.ndarray, y: np.ndarray, nb: int = 15):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < nb * 3:
        return np.array([]), np.array([]), np.array([])
    edges = np.quantile(x, np.linspace(0, 1, nb + 1))
    edges = np.unique(edges)
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    keep = [k for k in range(len(edges) - 1) if (idx == k).sum() > 1]
    cx = np.array([x[idx == k].mean() for k in keep])
    my = np.array([y[idx == k].mean() for k in keep])
    sy = np.array([y[idx == k].std() for k in keep])
    return cx, my, sy


def _welch(x: np.ndarray, fs: float):
    from scipy.signal import welch
    return welch(x, fs, nperseg=min(256, len(x)))


def acf(x: np.ndarray, nlag: int = 50) -> np.ndarray:
    x = x[np.isfinite(x)]
    x = x - x.mean()
    v = x @ x
    return np.array([1.0] + [x[:-k] @ x[k:] / v for k in range(1, nlag)]) if v > 0 else np.zeros(nlag)


def diagnose(tr: Trajectory, p: ParamSet, out_png: str | Path | None = None, title: str | None = None) -> dict:
    pred = free_replay(tr, p)
    res = pred - tr.q                    # sim - measured
    dt = float(np.median(np.diff(tr.t)))
    v = np.gradient(tr.q_filled(), dt, axis=0)
    stats: dict = {"traj": tr.name, "family": tr.family, "per_joint": {}}
    nlag = 50
    conf = 1.96 / np.sqrt(np.isfinite(res).sum(0).clip(1))
    for j, jn in enumerate(ARM_JOINTS):
        r = res[:, j]
        a = acf(r, nlag)
        # velocity structure: mean residual on each side of zero velocity (Coulomb signature)
        moving = np.abs(v[:, j]) > np.deg2rad(2)
        pos_side = np.nanmean(r[moving & (v[:, j] > 0)]) if (moving & (v[:, j] > 0)).any() else np.nan
        neg_side = np.nanmean(r[moving & (v[:, j] < 0)]) if (moving & (v[:, j] < 0)).any() else np.nan
        # reversal hysteresis: |residual| within 100 ms after a velocity sign change vs elsewhere
        sgn = np.sign(np.where(moving, v[:, j], 0))
        rev = np.where((sgn[1:] * sgn[:-1]) < 0)[0]
        near = np.zeros(tr.n, bool)
        for k in rev:
            near[k:k + int(0.1 / dt)] = True
        # spectral peak of the residual (limit cycle detection)
        rr = np.nan_to_num(r - np.nanmean(r))
        f, P = _welch(rr, 1.0 / dt)
        band = (f > 5.0) & (f < 0.45 / dt)   # above the commanded-motion band (tasks/excitation < 5 Hz)
        k = np.argmax(P * band) if band.any() else 0
        win = band & (np.abs(f - f[k]) <= 1.0)
        peak_frac = float(P[win].sum() / max(P[band].sum(), 1e-30)) if band.any() else 0.0
        temp = tr.extras.get("temperature")
        corr_temp = (float(np.corrcoef(np.nan_to_num(r), temp)[0, 1]) if temp is not None and np.nanstd(r) > 0
                     and np.std(temp) > 0 else None)
        stats["per_joint"][jn] = {
            "rmse_deg": float(np.rad2deg(np.sqrt(np.nanmean(r**2)))),
            "mean_deg": float(np.rad2deg(np.nanmean(r))),
            "coulomb_signature_deg": float(np.rad2deg(pos_side - neg_side)) if np.isfinite(pos_side - neg_side) else None,
            "reversal_abs_deg": float(np.rad2deg(np.nanmean(np.abs(r[near])))) if near.any() else None,
            "midstroke_abs_deg": float(np.rad2deg(np.nanmean(np.abs(r[~near & moving])))) if (~near & moving).any() else None,
            "acf_lag1": float(a[1]), "acf_lag10": float(a[10]) if len(a) > 10 else None,
            "frac_acf_outside_white_band": float(np.mean(np.abs(a[1:]) > conf[j])),
            "corr_with_temperature": corr_temp,
            "spectral_peak_hz": float(f[k]), "spectral_peak_power_frac": peak_frac,
        }
    worst = max(stats["per_joint"].items(), key=lambda kv: kv[1]["rmse_deg"])
    flags = []
    for jn, s in stats["per_joint"].items():
        if s["acf_lag10"] is not None and s["acf_lag10"] > 0.5:
            flags.append(f"{jn}: residual strongly autocorrelated (acf@100ms={s['acf_lag10']:.2f}) -> unmodelled dynamics")
        if s["reversal_abs_deg"] and s["midstroke_abs_deg"] and s["reversal_abs_deg"] > 1.5 * s["midstroke_abs_deg"]:
            flags.append(f"{jn}: error concentrates after velocity reversals "
                         f"({s['reversal_abs_deg']:.3f} vs {s['midstroke_abs_deg']:.3f} deg) -> backlash / stiction")
        if s["coulomb_signature_deg"] is not None and abs(s["coulomb_signature_deg"]) > 0.1:
            flags.append(f"{jn}: residual flips sign with velocity ({s['coulomb_signature_deg']:+.3f} deg) "
                         f"-> Coulomb friction mis-modelled")
        if s["spectral_peak_power_frac"] > 0.25:
            flags.append(f"{jn}: {100 * s['spectral_peak_power_frac']:.0f}% of residual power within ±1 Hz of "
                         f"{s['spectral_peak_hz']:.1f} Hz -> limit cycle the model lacks (backlash / dead-zone hunting)")
        if s["corr_with_temperature"] is not None and abs(s["corr_with_temperature"]) > 0.5:
            flags.append(f"{jn}: residual tracks temperature (r={s['corr_with_temperature']:.2f}) -> thermal drift")
    stats["worst_joint"] = worst[0]
    stats["flags"] = flags
    if out_png:
        _page(tr, res, v, stats, out_png, title or f"diagnose: {tr.name}")
        Path(out_png).with_suffix(".json").write_text(json.dumps(stats, indent=1))
    return stats


def _page(tr, res, v, stats, path, title):
    from . import plots
    plots._style()
    import matplotlib.pyplot as plt
    cols = [plots.S1, plots.S2, plots.S3, plots.S4, plots.S5]
    fig = plt.figure(figsize=(12, 8.5))
    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.3)
    ax = fig.add_subplot(gs[0, :])
    for j in range(5):
        ax.plot(tr.t, np.rad2deg(res[:, j]), color=cols[j], lw=1.2, label=plots.SHORT[ARM_JOINTS[j]])
    ax.axhline(0, color=plots.INK, lw=0.8)
    ax.set_ylabel("sim − meas [deg]"); ax.set_xlabel("time [s]"); ax.legend(ncol=5, fontsize=8)
    ax.set_title("residual time series")
    a1 = fig.add_subplot(gs[1, 0]); a2 = fig.add_subplot(gs[1, 1]); a3 = fig.add_subplot(gs[1, 2])
    for j in range(5):
        cx, my, _ = _binned(np.rad2deg(v[:, j]), np.rad2deg(res[:, j]))
        a1.plot(cx, my, "o-", color=cols[j], ms=4, lw=1.5)
        cx, my, _ = _binned(np.rad2deg(tr.q_filled()[:, j]), np.rad2deg(res[:, j]))
        a2.plot(cx, my, "o-", color=cols[j], ms=4, lw=1.5)
        a3.plot(np.arange(50) * 10, acf(res[:, j]), color=cols[j], lw=1.5)
    a1.set_xlabel("velocity [deg/s]"); a1.set_ylabel("mean residual [deg]"); a1.set_title("residual vs velocity")
    a2.set_xlabel("position [deg]"); a2.set_title("residual vs position")
    n = np.isfinite(res).sum(0).min()
    a3.axhspan(-1.96 / np.sqrt(n), 1.96 / np.sqrt(n), color=plots.GRID)
    a3.set_xlabel("lag [ms]"); a3.set_title("residual autocorrelation (band: white)")
    a4 = fig.add_subplot(gs[2, 0])
    temp = tr.extras.get("temperature")
    if temp is not None:
        for j in range(5):
            cx, my, _ = _binned(temp, np.rad2deg(res[:, j]), 10)
            a4.plot(cx, my, "o-", color=cols[j], ms=4, lw=1.5)
        a4.set_xlabel("servo temperature [°C]")
    a4.set_ylabel("mean residual [deg]"); a4.set_title("residual vs temperature")
    at = fig.add_subplot(gs[2, 1:])
    at.axis("off")
    lines = [f"{jn:13s} RMSE {s['rmse_deg']:.3f}°  acf@10ms {s['acf_lag1']:.2f}  reversal/mid "
             f"{(s['reversal_abs_deg'] or 0):.3f}/{(s['midstroke_abs_deg'] or 0):.3f}°" for jn, s in stats["per_joint"].items()]
    lines += [""] + (["Flags:"] + ["• " + f for f in stats["flags"][:6]] if stats["flags"] else ["No flags raised."])
    at.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=7.5, color=plots.INK)
    fig.suptitle(title, color=plots.INK)
    plots._save(fig, path)
