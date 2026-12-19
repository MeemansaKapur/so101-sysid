"""``sysid`` command line. Every report artefact is produced by one of these commands;
``sysid reproduce`` runs them all in dependency order."""

from __future__ import annotations

import json
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help="SO-101 system identification & sim-to-real fidelity")
REPORTS = Path(__file__).resolve().parents[2] / "reports"


@app.command()
def timestep():
    """Timestep convergence study -> reports/timestep_convergence.{md,png,json}."""
    from .timestep import run
    run()


@app.command()
def excite(evals: int = 240, seed: int = 0):
    """Optimise a Fourier excitation (min cond of the sensitivity matrix) vs random ones."""
    from .excitation_study import run
    run(evals=evals, seed=seed)


@app.command("phase-a")
def phase_a(seed: int = 0, bootstrap: int = 20, cma_evals: int = 900, multistart: int = 3):
    """Phase A headline: hidden truth -> calibration -> logs -> fit -> identifiability -> held-out eval."""
    from .pipeline import run_headline
    run_headline(seed=seed, bootstrap_B=bootstrap, cma_evals=cma_evals, multistart=multistart)


@app.command()
def grid(seeds: str = "1,2,3,4,5", conditions: str = ""):
    """Phase A experiment grid (resumable) -> reports/grid/grid.jsonl, then summarise."""
    from .grid import run_grid
    from .grid_report import summarise
    opt = _load_opt_spec()
    run_grid(REPORTS / "grid" / "grid.jsonl", seeds=tuple(int(s) for s in seeds.split(",")),
             conditions=[c for c in conditions.split(",") if c] or None, opt_spec=opt)
    summarise()


@app.command("grid-report")
def grid_report():
    """Rebuild grid tables/figures from reports/grid/grid.jsonl (no recompute)."""
    from .grid_report import summarise
    summarise()


@app.command()
def parity():
    """Cross-engine parity L1-L5 (pinocchio + MuJoCo URDF importer) -> reports/parity/."""
    from .parity_study import run
    run()


@app.command()
def diagnose(path: str, params: str = typer.Option(..., help="identified params YAML"), out: str = ""):
    """One-page residual report for any canonical-format trajectory file (.parquet)."""
    from . import io_canonical as io
    from .diagnose import diagnose as dg
    from .params import FitRecord
    tr = io.read(path)
    p = FitRecord.from_yaml(params).params
    o = out or str(REPORTS / "diagnose" / f"{tr.name}.png")
    Path(o).parent.mkdir(parents=True, exist_ok=True)
    s = dg(tr, p, o)
    typer.echo(json.dumps({"worst_joint": s["worst_joint"], "flags": s["flags"]}, indent=1))


@app.command()
def safety(name: str = "all"):
    """Run the pre-execution safety check on the designed trajectories."""
    from . import safety as sf
    from .trajectories import generators as G
    from .trajectories import ik_tasks as T
    specs = G.training_mix("full") + T.task_suite()
    bad = 0
    for s in specs:
        if name != "all" and s["name"] != name:
            continue
        r = sf.check(s)
        bad += not r.ok
        typer.echo(f"{'OK  ' if r.ok else 'FAIL'} {s['name']:28s} {r.reasons}")
    raise typer.Exit(1 if bad else 0)


@app.command()
def reproduce(quick: bool = False):
    """Regenerate every figure and table: timestep, excitation, Phase A, grid, parity, diagnostics."""
    from .excitation_study import run as ex
    from .grid import run_grid
    from .grid_report import summarise
    from .parity_study import run as par
    from .pipeline import run_headline
    from .timestep import run as ts
    ex(evals=60 if quick else 240)
    run_headline(bootstrap_B=3 if quick else 20, cma_evals=100 if quick else 900, multistart=0 if quick else 3)
    ts()
    run_grid(REPORTS / "grid" / "grid.jsonl", seeds=(1,) if quick else (1, 2, 3, 4, 5), opt_spec=_load_opt_spec())
    summarise()
    par()


def _load_opt_spec():
    import numpy as np
    f = REPORTS / "excitation" / "optimised_coeffs.npz"
    if not f.exists():
        return None
    from .trajectories.optimise_excitation import optimised_spec
    z = np.load(f)
    return optimised_spec(z["coeffs"], int(z["periods_eval"]), float(z["f0"]))


if __name__ == "__main__":
    app()
