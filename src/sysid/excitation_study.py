"""Excitation design study: optimised vs random Fourier trajectories (same harmonics, same length)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import plots, safety
from .model import REPO_ROOT
from .trajectories.optimise_excitation import _spec_from_coeffs, criterion, ee_ok, optimise, optimised_spec, sensitivity


def run(evals: int = 240, seed: int = 0, n_random: int = 30, out: Path | None = None, log=print) -> dict:
    out = Path(out or REPO_ROOT / "reports" / "excitation")
    out.mkdir(parents=True, exist_ok=True)
    nh, periods, f0 = 3, 2, 0.15
    rng = np.random.default_rng(1234 + seed)
    rand = []
    while len(rand) < n_random:
        c = rng.normal(size=(5, nh, 2)) * 0.5
        u = _spec_from_coeffs(c, periods, f0)
        if ee_ok(u):
            rand.append(criterion(sensitivity(u)[0]))
    log(f"[excite] random designs: log10 cond median {np.median(rand):.3f}, best {np.min(rand):.3f}")
    res = optimise(nh=nh, periods=periods, f0=f0, evals=evals, seed=seed, log=log)
    spec = optimised_spec(res["coeffs"], 6, f0)   # 6 periods ~ same duration as 3 random 2-period trajectories
    sr = safety.check(spec)
    log(f"[excite] optimised log10 cond {res['log10_cond']:.3f}; safety {'OK' if sr.ok else sr.reasons}")
    np.savez(out / "optimised_coeffs.npz", coeffs=res["coeffs"], periods=periods, periods_eval=6, f0=f0)
    summary = {"random_log10_cond": rand, "random_median": float(np.median(rand)), "random_best": float(np.min(rand)),
               "optimised_log10_cond": res["log10_cond"], "cond_ratio_median_over_opt": float(10 ** (np.median(rand) - res["log10_cond"])),
               "evals": evals, "seconds": res["seconds"], "safety_ok": sr.ok, "safety_reasons": sr.reasons,
               "history": res["history"], "criterion": "log10 cond(S), S = dq/dlog(theta) for kp, damping, armature, tau_max (x5) + delay"}
    (out / "excitation.json").write_text(json.dumps(summary, indent=1))
    plots.line_plot(np.arange(1, len(res["history"]) + 1), {"CMA-ES best in generation": np.array(res["history"])},
                    out / "excitation_convergence.png", "generation", "log10 cond(S)",
                    f"Excitation optimisation (random median {np.median(rand):.2f}, optimised {res['log10_cond']:.2f})",
                    hline=float(np.median(rand)), hline_label="median of 30 random designs")
    return summary
