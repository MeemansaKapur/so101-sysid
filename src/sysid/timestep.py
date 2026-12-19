"""Timestep convergence (context §4.3): prove the simulator timestep, don't pick it.

Windowed replay of the training excitation at dt in {4, 2, 1, 0.5, 0.25} ms against a 0.125 ms
reference, at the nominal parameters. Criterion: dt-induced trajectory error < 0.1x the sim-vs-real
error the identified model reaches (read from the Phase A summary if present).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import plots
from .model import REPO_ROOT
from .params import nominal_params
from .rollout import SIM_DT, WindowedProblem
from .trajectories import generators as G
from .truth_sim import TruthConfig, generate, sample_truth

DTS = [0.004, 0.002, 0.001, 0.0005, 0.00025]
REF_DT = 0.000125


def run(out: Path | None = None, log=print) -> dict:
    out = Path(out or REPO_ROOT / "reports")
    p = nominal_params()
    p.delay_s = 0.015
    train = generate(TruthConfig.ideal(sample_truth(0)), G.training_mix("full"), seed=0)
    ref = WindowedProblem(train, dt=REF_DT).predict(p)
    rows = []
    for dt in DTS:
        pr = WindowedProblem(train, dt=dt).predict(p)
        d = np.rad2deg(pr - ref)
        rows.append({"dt_ms": dt * 1e3, "rms_deg": float(np.sqrt(np.mean(d**2))), "max_deg": float(np.abs(d).max()),
                     "p99_deg": float(np.percentile(np.abs(d), 99))})
        log(f"[timestep] dt {dt * 1e3:5.3f} ms: rms {rows[-1]['rms_deg']:.4f} deg, max {rows[-1]['max_deg']:.3f} deg")
    target = 0.29
    sp = REPO_ROOT / "reports" / "phase_a" / "summary.json"
    if sp.exists():
        s = json.loads(sp.read_text())
        ids = [h["rmse_deg"] for h in s["heldout"] if h["model"] == "identified"]
        if ids:
            target = float(np.median(ids))
    thr = 0.1 * target
    chosen = next((r for r in rows if r["dt_ms"] == SIM_DT * 1e3), None)
    res = {"reference_dt_ms": REF_DT * 1e3, "rows": rows, "target_fidelity_rmse_deg": target, "threshold_deg": thr,
           "chosen_dt_ms": SIM_DT * 1e3, "chosen_passes": bool(chosen and chosen["rms_deg"] < thr),
           "passing_dts_ms": [r["dt_ms"] for r in rows if r["rms_deg"] < thr]}
    (out / "timestep_convergence.json").write_text(json.dumps(res, indent=1))
    plots.line_plot([r["dt_ms"] for r in rows], {"RMS error": np.array([r["rms_deg"] for r in rows]),
                                                 "max error": np.array([r["max_deg"] for r in rows])},
                    out / "timestep_convergence.png", "timestep [ms]", "error vs 0.125 ms reference [deg]",
                    "Timestep convergence (windowed replay, training mix)", logx=True, logy=True, hline=thr,
                    hline_label=f"0.1 x target fidelity ({thr:.3f} deg)")
    md = ["# Timestep convergence", "", f"Reference: {REF_DT * 1e3} ms implicitfast. Criterion: RMS trajectory error "
          f"< 0.1 x the identified model's held-out RMSE ({target:.3f} deg) = **{thr:.4f} deg**.", "",
          "| dt [ms] | RMS [deg] | p99 [deg] | max [deg] | passes |", "|---|---|---|---|---|"]
    md += [f"| {r['dt_ms']:g} | {r['rms_deg']:.4f} | {r['p99_deg']:.3f} | {r['max_deg']:.3f} | "
           f"{'yes' if r['rms_deg'] < thr else 'no'} |" for r in rows]
    md += ["", f"Chosen identifier timestep: **{SIM_DT * 1e3:g} ms** ({'passes' if res['chosen_passes'] else 'FAILS'}). "
           "2 ms was the initial choice and was rejected even where it passes the RMS criterion: its worst-case "
           "error is several times larger, and torque-saturation switching "
           "becomes quantised to the step grid at 2 ms (the servo crosses its ±0.17 deg linear band in under one "
           "step), which made finite-difference gradients inconsistent (gradient components changed by >3x "
           "between FD steps 1e-2 and 1e-4) and stalled the trust-region solver. See DECISIONS.md D-07."]
    (out / "timestep_convergence.md").write_text("\n".join(md) + "\n")
    return res
