"""Summarise the Phase A grid: tables + figures from reports/grid/grid.jsonl (no recompute)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .model import REPO_ROOT

KINDS = ["kp", "damping", "frictionloss", "armature", "tau_max", "delay_s"]
ORDER = ["inverse_crime", "noise0_unmod", "baseline", "noise3_unmod", "noise1_nounmod", "len30s", "len8min",
         "exc_steps", "exc_chirps", "exc_fourier", "exc_fourier_opt"]
LABEL = {"inverse_crime": "inverse crime (same class, no noise)", "noise0_unmod": "no noise, unmodelled on",
         "baseline": "baseline: noise x1, unmodelled on, 2 min", "noise3_unmod": "noise x3, unmodelled on",
         "noise1_nounmod": "noise x1, unmodelled OFF", "len30s": "30 s of data", "len8min": "8 min of data",
         "exc_steps": "steps only", "exc_chirps": "chirps only", "exc_fourier": "random Fourier (43 s)",
         "exc_fourier_opt": "optimised Fourier (43 s)"}


def load(path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = Path(path or REPO_ROOT / "reports" / "grid" / "grid.jsonl")
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    prow, frow = [], []
    for r in recs:
        for p in r["params"]:
            kind = p["param"].split("[")[0]
            prow.append({"cond": r["cond"], "seed": r["seed"], "param": p["param"], "kind": kind,
                         "abs_rel_err": abs(p["rel_err"]), "identifiable": p["rel_ci95_eff"] < 1.0 if kind != "delay_s"
                         else p["rel_ci95_eff"] < 0.005,
                         "in_ci": p["in_ci"], "in_ci_eff": p["in_ci_eff"]})
        frow.append({"cond": r["cond"], "seed": r["seed"], "train_s": r["train_s"], "fit_s": r["fit_s"],
                     "cond_number": r["cond_number"], "tau_int": r["tau_int"],
                     **{f"rmse_{k}": v for k, v in r["val_rmse"].items()},
                     **{f"ee95_{k}": v for k, v in r["val_ee_p95"].items()}})
    return pd.DataFrame(prow), pd.DataFrame(frow)


def summarise(out: Path | None = None) -> pd.DataFrame:
    out = Path(out or REPO_ROOT / "reports" / "grid")
    P, F = load(out / "grid.jsonl")
    conds = [c for c in ORDER if c in set(F.cond)]
    rows = []
    for c in conds:
        p, f = P[P.cond == c], F[F.cond == c]
        row = {"condition": c, "seeds": int(f.seed.nunique()), "train_s": float(f.train_s.median()),
               "fit_s": float(f.fit_s.median())}
        for k in KINDS:
            pk = p[p.kind == k]
            idf = pk[pk.identifiable]
            row[f"{k}_med_err_%"] = 100 * float(pk.abs_rel_err.median())
            row[f"{k}_ident_%"] = 100 * float(pk.identifiable.mean())
            row[f"{k}_within10_%"] = 100 * float((idf.abs_rel_err < 0.10).mean()) if len(idf) else np.nan
        idf = p[p.identifiable]
        row["ident_within10_%"] = 100 * float((idf.abs_rel_err < 0.10).mean()) if len(idf) else np.nan
        row["ident_within10_or_ci_%"] = 100 * float(((idf.abs_rel_err < 0.10) | idf.in_ci_eff).mean()) if len(idf) else np.nan
        row["coverage_naive_%"] = 100 * float(idf.in_ci.mean()) if len(idf) else np.nan
        row["coverage_eff_%"] = 100 * float(idf.in_ci_eff.mean()) if len(idf) else np.nan
        row["val_rmse_identified"] = float(f.rmse_identified.mean())
        row["val_rmse_oracle"] = float(f.rmse_oracle.mean())
        row["val_rmse_nominal"] = float(f.rmse_nominal.mean())
        row["log10_cond"] = float(np.log10(f.cond_number).median())
        rows.append(row)
    S = pd.DataFrame(rows).set_index("condition")
    S.to_csv(out / "grid_summary.csv")
    _figures(S, out)
    _markdown(S, out)
    return S


def _figures(S: pd.DataFrame, out: Path) -> None:
    plots._style()
    import matplotlib.pyplot as plt
    conds = list(S.index)
    y = np.arange(len(conds))[::-1]
    cols = [plots.S1, plots.S2, plots.S3, plots.S4, plots.S5, "#6a4ce2"]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(conds) + 1.5))
    for k, c in zip(KINDS, cols):
        ax.plot(S[f"{k}_med_err_%"].values, y, "o", color=c, ms=7, label=k)
    ax.axvline(10, color=plots.INK2, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(y, [LABEL.get(c, c) for c in conds])
    ax.set_xlabel("median |relative error| over joints and seeds [%] (log)")
    ax.set_title("Parameter recovery by condition (dashed: 10 %)")
    ax.legend(ncol=3, fontsize=8, loc="lower right")
    plots._save(fig, out / "grid_recovery.png")

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(conds) + 1.5))
    ax.plot(S["val_rmse_nominal"].values, y, "x", color=plots.S2, ms=8, mew=2, label="nominal (+calib.)")
    ax.plot(S["val_rmse_identified"].values, y, "o", color=plots.S1, ms=7, label="identified")
    ax.plot(S["val_rmse_oracle"].values, y, "d", color=plots.S3, ms=7, label="oracle (true params, same class)")
    ax.set_yticks(y, [LABEL.get(c, c) for c in conds])
    ax.set_xlabel("held-out task RMSE [deg] (mean over seeds)")
    ax.set_title("Held-out fidelity by condition")
    ax.legend(fontsize=8)
    plots._save(fig, out / "grid_heldout.png")

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(conds) + 1.5))
    ax.plot(S["coverage_naive_%"].values, y, "o", color=plots.S2, ms=7, label="naive Jacobian CI")
    ax.plot(S["coverage_eff_%"].values, y, "o", color=plots.S1, ms=7, label="autocorrelation-corrected CI")
    ax.axvline(95, color=plots.INK2, ls="--", lw=1)
    ax.set_xlim(0, 100)
    ax.set_yticks(y, [LABEL.get(c, c) for c in conds])
    ax.set_xlabel("95 % CI coverage of the truth, identifiable parameters [%] (dashed: nominal 95 %)")
    ax.set_title("Are the confidence intervals honest?")
    ax.legend(fontsize=8, loc="lower left")
    plots._save(fig, out / "grid_coverage.png")


def _markdown(S: pd.DataFrame, out: Path) -> None:
    md = ["# Phase A experiment grid", "",
          "One factor at a time around the baseline; a fresh hidden truth per seed. *Identifiable* = relative 95 % CI "
          "(autocorrelation-corrected) < 100 % (delay: < ±5 ms). Coverage is over identifiable parameters.", "",
          "| condition | seeds | data [s] | kp err | damping err | friction err | armature err | tau_max err | delay err "
          "| identifiable within ±10 % | ... or inside CI | coverage naive / corrected | held-out RMSE nominal → identified (oracle) [deg] |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, r in S.iterrows():
        md.append(f"| {LABEL.get(c, c)} | {r.seeds} | {r.train_s:.0f} | " +
                  " | ".join(f"{r[f'{k}_med_err_%']:.1f}% ({r[f'{k}_ident_%']:.0f}% id.)" for k in KINDS) +
                  f" | {r['ident_within10_%']:.0f}% | {r['ident_within10_or_ci_%']:.0f}% | {r['coverage_naive_%']:.0f}% / "
                  f"{r['coverage_eff_%']:.0f}% | {r.val_rmse_nominal:.3f} → {r.val_rmse_identified:.3f} ({r.val_rmse_oracle:.3f}) |")
    md += ["", "Errors are medians of |relative error| over 5 joints × seeds; '(x% id.)' = share of those parameters "
           "classed identifiable.", ""]
    (out / "GRID.md").write_text("\n".join(md))
