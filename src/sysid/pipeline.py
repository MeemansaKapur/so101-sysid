"""Phase A end-to-end: hidden truth -> calibration -> logs -> validation -> staged fit ->
identifiability -> held-out evaluation -> report artefacts.

Data splits (by session and trajectory, never by time within a trajectory):

* S1-train    excitation mix (steps, chirps, sweeps, Fourier, holds)
* S1-val      task-like pick-and-place at 0.6x / 1x / 1.6x speed, same day  -> model selection only
* S1-payload  pick-and-place carrying a 50 g known payload (outside the training distribution)
* S2-test     a different day: drifted truth (warm gearbox, lower supply), tasks + Fourier + chirps

S2 is never used for any decision; it is the honest number.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import io_canonical as io
from . import plots, safety
from .calibration import calibrate, simulate_observations
from .evaluate import bode, evaluate, summarize
from .fit import (DYN_KINDS, SINGLE_JOINT_FAMILIES, FitConfig, _jparams, bootstrap, cma_check, identify,
                  prune_refit)
from .identifiability import Z95, analyze, confounded_directions
from .model import REPO_ROOT, export_mjcf
from .objective import Objective
from .params import ARM_JOINTS, FitRecord, ParamSet, ParamSpace, nominal_params
from .rollout import WindowedProblem
from .trajectories import generators as G
from .trajectories import ik_tasks as T
from .truth_sim import TruthConfig, drift_params, generate, sample_truth

PAYLOAD_KG = 0.050


def git_sha() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "uncommitted"


def safe_specs(specs: list[dict], payload_kg: float = 0.0, log=print) -> list[dict]:
    out = []
    for s in specs:
        r = safety.check(s, payload_kg=payload_kg)
        if r.ok:
            out.append(s)
        else:
            log(f"[safety] rejected {s['name']}: {r.reasons}")
    return out


def tag(specs: list[dict], session: str, salt: int) -> list[dict]:
    return [{**s, "session_id": session, "rng_seed": salt + i} for i, s in enumerate(specs)]


def build_sessions(truth: ParamSet, seed: int, truth_cfg_fn=TruthConfig.realistic, train_mix: str = "full",
                   train_seconds: float | None = None, log=print) -> dict[str, list]:
    t0 = time.time()
    train_specs = G.training_mix(train_mix)
    if train_seconds:
        train_specs = G.truncate_to(train_specs, train_seconds)
    sets = {
        "S1-train": (tag(safe_specs(train_specs, log=log), "S1", 0), truth, 0.0),
        "S1-val": (tag(safe_specs(T.task_suite((101, 102, 103)), log=log), "S1", 1000), truth, 0.0),
        "S1-payload": (tag(safe_specs(T.task_suite((104, 105), (1.0,)), PAYLOAD_KG, log=log), "S1", 2000),
                       truth, PAYLOAD_KG),
        "S2-test": (tag(safe_specs(T.task_suite((106, 107, 108)) + [G.fourier(41), G.chirp(1, amp_deg=2.0),
                                                                     G.chirp(3, amp_deg=2.0)], log=log),
                        "S2", 3000), drift_params(truth), 0.0),
    }
    out = {}
    for name, (specs, tp, payload) in sets.items():
        cfg = truth_cfg_fn(tp)
        out[name] = generate(cfg, specs, seed=seed, payload_kg=payload)
    log(f"[data] generated {sum(len(v) for v in out.values())} trajectories "
        f"({sum(tr.duration for v in out.values() for tr in v):.0f} s) in {time.time() - t0:.0f} s")
    return out


def persist_and_validate(sessions: dict[str, list], root: Path, log=print) -> dict[str, list]:
    """Write canonical files, read them back (format round trip) and run validators before any fit."""
    back, bad = {}, []
    for name, trajs in sessions.items():
        back[name] = []
        for tr in trajs:
            f = io.write(tr, root / name)
            back[name].append(io.read(f))
        ok, reps = io.validate_all(back[name])
        bad += [r for r in reps if not r.passed]
    log(f"[validate] {sum(len(v) for v in back.values())} files, {len(bad)} failed validation")
    for r in bad:
        log(f"   {r.name}: {r.checks}")
    if bad:
        raise RuntimeError("validation failed; refusing to fit")
    return back


def oracle_params(truth: ParamSet) -> ParamSet:
    """True parameters in the identifier's model class: the best this model class can do."""
    return truth.copy()


def run_headline(seed: int = 0, out: Path | None = None, bootstrap_B: int = 20, cma_evals: int = 900,
                 multistart: int = 3, train_seconds: float | None = None, write_models: bool = True,
                 log=print) -> dict:
    out = Path(out or REPO_ROOT / "reports" / "phase_a")
    out.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    nominal = nominal_params()
    truth = sample_truth(seed)
    (out / "truth_HIDDEN.yaml").write_text(yaml.safe_dump(
        {"note": "Phase A hidden ground truth; read only by evaluation, never by the identifier.",
         "seed": seed, "params": truth.to_dict(), "different_day": drift_params(truth).to_dict()}, sort_keys=False))

    # 1. static calibration (simulated camera session, 20 poses, base tag)
    calib = {}
    for mode in ("base_tag", "camera_only"):
        r = calibrate(simulate_observations(truth, n=20, seed=seed, mode=mode))
        calib[mode] = r
    q0_hat = calib["base_tag"].offset
    log(f"[calib] offset error (deg) base_tag {np.round(np.rad2deg(q0_hat - truth.q0_offset), 3)}; "
        f"camera_only {np.round(np.rad2deg(calib['camera_only'].offset - truth.q0_offset), 3)}")

    # 2. data
    sessions = build_sessions(truth, seed, train_seconds=train_seconds, log=log)
    sessions = persist_and_validate(sessions, out / "data" if not write_models else REPO_ROOT / "data" / "phase_a",
                                    log=log)
    train = sessions["S1-train"]

    # 3. staged fit (stage 2 with multistart), no pruning yet
    cfg = FitConfig(multistart=multistart, prune=False)
    res = identify(train, cfg, nominal=nominal, q0_offset=q0_hat, log=log)
    obj3 = res.objective_final
    x3 = res.stages[-1].x

    # 4. pruning-rule selection on S1-val (never on S2)
    rules = {"none": None, "ci_only": (1.0, 1.01), "ci+corr0.995": (1.0, 0.995), "ci+corr0.95": (1.0, 0.95)}
    candidates, rule_rows = {}, []
    for rname, rule in rules.items():
        if rule is None:
            candidates[rname] = (res.params, obj3, res.ident_full, [])
        else:
            o = prune_refit(obj3, res.ident_full, x3, cfg, rel_ci_max=rule[0], corr_max=rule[1], log=log)
            candidates[rname] = (res.params, obj3, res.ident_full, []) if o is None else (o[0], o[2], o[3], o[4])
        df, _ = evaluate(sessions["S1-val"], {rname: candidates[rname][0]})
        sm = summarize(df)
        rule_rows.append({"rule": rname, "n_free": len(candidates[rname][1].space.names),
                          "val_rmse_deg": float(sm.rmse_deg.iloc[0]), "val_ee_p95_mm": float(sm.ee_p95_mm.iloc[0])})
        log(f"[select] {rname:14s} free={rule_rows[-1]['n_free']:2d} S1-val RMSE {rule_rows[-1]['val_rmse_deg']:.4f} deg")
    # Rule: prune only individually undetermined parameters (CI-only). The comparison above is a
    # sensitivity check on S1-val; it is reported, and the rule is overridden only if CI-only were
    # more than 2 % worse than the best alternative.
    best_val = min(r["val_rmse_deg"] for r in rule_rows)
    ci_val = next(r["val_rmse_deg"] for r in rule_rows if r["rule"] == "ci_only")
    best = "ci_only" if ci_val <= 1.02 * best_val else min(rule_rows, key=lambda r: r["val_rmse_deg"])["rule"]
    params_id, obj_id, ident_id, pruned = candidates[best]
    log(f"[select] pruning rule used: {best} (S1-val RMSE spread across rules "
        f"{min(r['val_rmse_deg'] for r in rule_rows):.4f}-{max(r['val_rmse_deg'] for r in rule_rows):.4f} deg)")
    space_id = obj_id.space

    # 5. global checks: CMA-ES per joint (stage-2 problems) + local CMA polish of the final fit
    cma_rows = []
    for j in range(5):
        sub = [t for t in train if t.family in SINGLE_JOINT_FAMILIES and t.meta.get("joint") == j]
        start = nominal.copy(); start.q0_offset = q0_hat; start.delay_s = res.delay_xcorr
        sp = ParamSpace(_jparams(j) + ["delay_s"], nominal, fixed=start)
        jw = np.zeros(5); jw[j] = 1.0
        ob = Objective(WindowedProblem(sub), sp, res.sigma, cfg.lam, joint_weights=jw)
        st2 = next(s for s in res.stages if s.name == f"stage2_{ARM_JOINTS[j]}")
        c = cma_check(ob, sp.to_x(start), sigma0=0.4, max_evals=cma_evals, seed=j)
        trf_cost = ob.cost(st2.x)
        cma_rows.append({"joint": ARM_JOINTS[j], "trf_best_cost": trf_cost, "cma_cost": c["cost"],
                         "cma_evals": c["evals"], "cma_seconds": c["seconds"],
                         "multistart_costs": st2.extra.get("multistart_costs"),
                         "cma_minus_trf_rel": (c["cost"] - trf_cost) / trf_cost})
        log(f"[cma] {ARM_JOINTS[j]:13s} trf {trf_cost:10.1f}  cma {c['cost']:10.1f}  ({c['evals']} evals)")

    # 6. bootstrap on the chosen parameter set
    xb = bootstrap(obj_id, space_id.to_x(params_id), B=bootstrap_B, seed=seed, max_nfev=5, cfg=cfg, log=log)
    boot_lo, boot_hi = np.percentile(xb, 2.5, axis=0), np.percentile(xb, 97.5, axis=0)
    boot_ci = {n: (space_id.from_x(np.where(np.arange(space_id.n) == i, boot_lo, space_id.to_x(params_id))).get(n),
                   space_id.from_x(np.where(np.arange(space_id.n) == i, boot_hi, space_id.to_x(params_id))).get(n))
               for i, n in enumerate(space_id.names)}

    # 7. evaluation
    calib_only = nominal.copy(); calib_only.q0_offset = q0_hat
    models = {"nominal": nominal, "nominal+calib": calib_only, "identified": params_id, "oracle": oracle_params(truth)}
    all_rows, preds = [], {}
    for sname in ("S1-val", "S1-payload", "S2-test"):
        df, pr = evaluate(sessions[sname], models, ref_offset=truth.q0_offset)
        df["set"] = sname
        all_rows.append(df)
        preds.update({(sname,) + k: v for k, v in pr.items()})
    # the oracle on S2 is the drifted truth (what a re-identification could at best reach)
    df2, pr2 = evaluate(sessions["S2-test"], {"oracle": oracle_params(drift_params(truth))}, ref_offset=truth.q0_offset)
    df2["set"] = "S2-test"
    allm = pd.concat([d[~((d.set == "S2-test") & (d.model == "oracle"))] for d in all_rows] + [df2])
    preds.update({("S2-test",) + k: v for k, v in pr2.items()})
    allm.to_csv(out / "heldout_metrics_long.csv", index=False)
    summ = summarize(allm, by=("set", "model"))
    summ.to_csv(out / "heldout_summary.csv")
    log("\n" + summ.round(4).to_string())

    # 8. artefacts: parameter table, YAML, MJCF, figures
    idr = {r["param"]: r for r in ident_id.summary_rows(space_id, truth)}
    full_rows = []
    for n in res.space_full.names:
        r = {"param": n, "value": params_id.get(n), "truth": truth.get(n), "nominal": nominal.get(n),
             "fixed": n not in space_id.names}
        if n in idr:
            r.update({k: idr[n][k] for k in ("ci95_lo", "ci95_hi", "ci95eff_lo", "ci95eff_hi", "rel_ci95")})
            r["boot_lo"], r["boot_hi"] = boot_ci[n]
        r["rel_err"] = (r["value"] - r["truth"]) / r["truth"]
        r["in_ci95eff"] = bool(n in idr and r["ci95eff_lo"] <= r["truth"] <= r["ci95eff_hi"])
        r["in_boot"] = bool(n in idr and r["boot_lo"] <= r["truth"] <= r["boot_hi"])
        full_rows.append(r)
    ptab = pd.DataFrame(full_rows)
    ptab.to_csv(out / "parameter_recovery.csv", index=False)
    plots.param_recovery(full_rows, out / "param_recovery.png",
                         f"Phase A parameter recovery, seed {seed} (realistic noise + unmodelled effects)")
    plots.singular_values(res.ident_full.singular_values, out / "singular_values_full.png",
                          confounded_directions(res.ident_full, 3), "Full 26-parameter Jacobian")
    plots.corr_heatmap(res.ident_full.corr, res.ident_full.names, out / "correlation_full.png",
                       "Parameter correlation (full set, stage 3)")
    tr = next(t for t in sessions["S2-test"] if t.family == "task" and t.meta.get("speed") == 1.6)
    plots.heldout_traces(tr.t, tr.q, {m: preds[("S2-test", m, tr.name)] for m in ("nominal", "identified")},
                         out / "heldout_trace_S2.png", f"Held-out, different day: {tr.name}")
    plots.model_bars(summ, out / "heldout_rmse.png", "rmse_deg", "joint RMSE [deg]",
                     "Held-out joint-position RMSE (open-loop replay)")
    plots.model_bars(summ, out / "heldout_ee_p95.png", "ee_ref_p95_mm", "EE error p95 [mm]",
                     "Held-out EE error vs external reference (p95)")
    for ch in [t for t in sessions["S2-test"] if t.family == "chirp"]:
        j = ch.meta["joint"]
        b = {m: bode(ch, preds[("S2-test", m, ch.name)], j) for m in ("nominal", "identified")}
        plots.bode_plot(b, out / f"bode_{ARM_JOINTS[j]}_S2.png", f"Chirp response, {ARM_JOINTS[j]} (S2, held out)")

    sha = git_sha()
    rec = FitRecord(params_id, list(space_id.names),
                    {n: (idr[n]["ci95eff_lo"], idr[n]["ci95eff_hi"]) for n in idr},
                    {"date": time.strftime("%Y-%m-%d"), "code_git_sha": sha, "phase": "A (sim-to-sim)",
                     "truth_seed": seed, "data_sessions": ["S1"], "training_trajectories": [t.name for t in train],
                     "pruning_rule": best, "pruned": [list(p) for p in pruned],
                     "q0_offset_source": "static calibration, base tag, 20 poses",
                     "ci_method": "window-clustered sandwich covariance of the OE residuals",
                     "bootstrap_ci95": {n: list(v) for n, v in boot_ci.items()}, "lambda_prior": cfg.lam,
                     "sim_dt": 0.0005, "integrator": "implicitfast"})
    stamp = time.strftime("%Y%m%d")
    if write_models:
      rec.to_yaml(REPO_ROOT / "models" / "so101" / "params" / f"so101_identified_phaseA_{stamp}.yaml")
      export_mjcf(params_id, REPO_ROOT / "models" / "so101" / f"so101_identified_phaseA_{stamp}.xml",
                f"so101-sysid Phase A identified parameters, code {sha}, see params/so101_identified_phaseA_{stamp}.yaml")

    summary = {
        "seed": seed, "seconds_total": time.time() - T0, "fit_seconds": res.seconds,
        "train_duration_s": sum(t.duration for t in train), "n_train_traj": len(train),
        "noise_sigma_deg": np.rad2deg(res.sigma).tolist(), "delay_xcorr_ms": 1e3 * res.delay_xcorr,
        "delay_true_ms": 1e3 * truth.delay_s, "delay_est_ms": 1e3 * params_id.delay_s,
        "stages": [{k: v for k, v in asdict(s).items() if k not in ("x", "names")} for s in res.stages],
        "pruning_selection": rule_rows, "pruning_rule": best, "pruned": [list(p) for p in pruned],
        "ident_full": {"cond": res.ident_full.cond, "tau_int": res.ident_full.tau_int,
                       "sigma2_hat": res.ident_full.sigma2_hat,
                       "weakest": confounded_directions(res.ident_full, 5)},
        "ident_final": {"cond": ident_id.cond, "tau_int": ident_id.tau_int},
        "calibration": {m: {"offset_err_deg": np.rad2deg(c.offset - truth.q0_offset).tolist(),
                            "ci95_deg": (Z95 * np.rad2deg(c.se)).tolist(), "rms_pos_mm": c.rms_pos_mm,
                            "min_singular_value": float(c.singular_values.min())} for m, c in calib.items()},
        "cma": cma_rows,
        "coverage": {"jacobian_eff": float(ptab[~ptab.fixed].in_ci95eff.mean()),
                     "bootstrap": float(ptab[~ptab.fixed].in_boot.mean())},
        "heldout": json.loads(summ.reset_index().to_json(orient="records")),
        "git_sha": sha,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    log(f"[done] Phase A headline in {time.time() - T0:.0f} s -> {out}")
    return summary
