"""Parity study on logged data: identified params + held-out S2 trajectories from data/phase_a."""

from __future__ import annotations

from pathlib import Path

from . import io_canonical as io
from .model import REPO_ROOT
from .params import FitRecord
from .parity.report import run_parity


def latest_identified() -> Path:
    files = sorted((REPO_ROOT / "models" / "so101" / "params").glob("so101_identified_phaseA_*.yaml"))
    if not files:
        raise FileNotFoundError("run `sysid phase-a` first")
    return files[-1]


def run(log=print) -> dict:
    p = FitRecord.from_yaml(latest_identified()).params
    root = REPO_ROOT / "data" / "phase_a"
    s2 = [t for t in io.read_session(root / "S2-test", "S2") if t.family == "task"]
    eval_trajs = [t for t in s2 if t.meta.get("speed") in (1.0, 1.6)][:2]
    s1 = io.read_session(root / "S1-train", "S1")
    pick = [t for t in s1 if t.name in ("fourier_s1", "chirp_elbow_flex")]
    reid = [t.slice(0, min(t.n, 600), t.name + "_6s") for t in pick]
    return run_parity(p, eval_trajs, reid, log=log)
