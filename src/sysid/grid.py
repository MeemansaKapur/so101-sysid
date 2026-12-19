"""Phase A experiment grid (context §8.4): when does the method work?

One-factor-at-a-time around a baseline (realistic noise, unmodelled effects on, 2-minute
cut of the full mix), with a fresh hidden truth per seed. Factors:

* noise level        none / realistic / 3x realistic           (unmodelled on)
* unmodelled effects off / on                                    (realistic noise)
* inverse crime      identifier's own model class, no noise    (reference)
* data length        30 s / 2 min / 8 min                       (full mix)
* excitation         steps / chirps / Fourier (random) / Fourier (optimised, same length as random) / full

Per fit: relative error of every parameter, whether it is identifiable (rel. 95 % CI < 100 %),
whether its 95 % CI covers the truth (naive and window-clustered sandwich), held-out RMSE on
task-like motions vs the oracle (true parameters, same model class). Results append to a JSONL
file, so the grid resumes after an interruption.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .calibration import calibrate, simulate_observations
from .evaluate import evaluate, summarize
from .fit import FitConfig, identify
from .trajectories import generators as G
from .trajectories import ik_tasks as T
from .truth_sim import TruthConfig, generate, sample_truth

BASE_SECONDS = 120.0


def _specs(excitation: str, seconds: float | None, opt_spec: dict | None) -> list[dict]:
    if excitation == "full":
        sp = G.training_mix("full")
        return G.truncate_to(sp, seconds) if seconds else sp
    if excitation == "steps":
        return G.training_mix("steps")
    if excitation == "chirps":
        return G.training_mix("chirps")
    if excitation == "fourier":
        return G.training_mix("fourier", fourier_seeds=(1, 2, 3))
    if excitation == "fourier_opt":
        assert opt_spec is not None
        return [opt_spec]
    raise ValueError(excitation)


CONDITIONS = {
    #  name               noise  unmodelled  ideal   excitation    seconds
    "inverse_crime":     (0.0, False, True, "full", BASE_SECONDS),
    "noise0_unmod":      (0.0, True, False, "full", BASE_SECONDS),
    "baseline":          (1.0, True, False, "full", BASE_SECONDS),
    "noise3_unmod":      (3.0, True, False, "full", BASE_SECONDS),
    "noise1_nounmod":    (1.0, False, False, "full", BASE_SECONDS),
    "len30s":            (1.0, True, False, "full", 30.0),
    "len8min":           (1.0, True, False, "full", None),
    "exc_steps":         (1.0, True, False, "steps", None),
    "exc_chirps":        (1.0, True, False, "chirps", None),
    "exc_fourier":       (1.0, True, False, "fourier", None),
    "exc_fourier_opt":   (1.0, True, False, "fourier_opt", None),
}


def run_one(cond: str, seed: int, opt_spec: dict | None = None, log=print) -> dict:
    noise, unmod, ideal, exc, secs = CONDITIONS[cond]
    truth = sample_truth(seed)
    cfg_fn = (lambda p: TruthConfig.ideal(p)) if ideal else (lambda p: TruthConfig.realistic(p, noise, unmod))
    specs = [{**s, "rng_seed": i} for i, s in enumerate(_specs(exc, secs, opt_spec))]
    train = generate(cfg_fn(truth), specs, seed=seed)
    val = generate(cfg_fn(truth), [{**s, "rng_seed": 500 + i} for i, s in enumerate(T.task_suite((101, 102), (1.0,)))],
                   seed=seed)
    if ideal:
        q0 = truth.q0_offset.copy()  # inverse crime: perfect calibration as well
    else:
        q0 = calibrate(simulate_observations(truth, n=20, seed=seed, mode="base_tag",
                                             noise_std=simulate_noise(noise))).offset
    t0 = time.time()
    res = identify(train, FitConfig(prune=False, max_nfev_stage3=20), q0_offset=q0, log=lambda *a: None)
    idf = res.ident_full
    rows = idf.summary_rows(res.space_full, truth)
    params = []
    for i, r in enumerate(rows):
        params.append({"param": r["param"], "rel_err": (r["value"] - r["truth"]) / r["truth"],
                       "rel_ci95": r["rel_ci95"], "rel_ci95_eff": float(np.exp(1.96 * idf.se_x_eff[i]) - 1)
                       if res.space_full.is_log(i) else float(1.96 * idf.se_x_eff[i] * 0.01),
                       "in_ci": bool(r["ci95_lo"] <= r["truth"] <= r["ci95_hi"]),
                       "in_ci_eff": bool(r["ci95eff_lo"] <= r["truth"] <= r["ci95eff_hi"])})
    df, _ = evaluate(val, {"identified": res.params, "oracle": truth, "nominal": _nominal_with(q0)})
    sm = summarize(df)
    out = {"cond": cond, "seed": seed, "train_s": sum(t.duration for t in train), "fit_s": time.time() - t0,
           "cond_number": idf.cond, "tau_int": idf.tau_int, "params": params,
           "val_rmse": {m: float(sm.loc[m, "rmse_deg"]) for m in sm.index},
           "val_ee_p95": {m: float(sm.loc[m, "ee_p95_mm"]) for m in sm.index},
           "calib_err_deg": np.rad2deg(q0 - truth.q0_offset).tolist()}
    log(f"[grid] {cond:16s} seed {seed}: fit {out['fit_s']:.0f}s, val RMSE id {out['val_rmse']['identified']:.3f} "
        f"oracle {out['val_rmse']['oracle']:.3f} nominal {out['val_rmse']['nominal']:.3f}")
    return out


def simulate_noise(mult: float) -> float:
    from .truth_sim import TICK
    return 0.5 * TICK * mult


def _nominal_with(q0):
    from .params import nominal_params
    p = nominal_params()
    p.q0_offset = q0
    return p


def run_grid(out_file: Path, seeds=(1, 2, 3, 4, 5), conditions=None, opt_spec: dict | None = None, log=print) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_file.exists():
        for line in out_file.read_text().splitlines():
            d = json.loads(line)
            done.add((d["cond"], d["seed"]))
    for cond in conditions or CONDITIONS:
        for s in seeds:
            if (cond, s) in done:
                continue
            if cond == "exc_fourier_opt" and opt_spec is None:
                log("[grid] skipping exc_fourier_opt: no optimised spec")
                continue
            rec = run_one(cond, s, opt_spec, log=log)
            with out_file.open("a") as f:
                f.write(json.dumps(rec, default=float) + "\n")
