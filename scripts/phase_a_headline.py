"""Phase A headline run: one hidden truth (seed 0), full pipeline, all report artefacts."""
import argparse

from sysid.pipeline import run_headline

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=20)
    ap.add_argument("--cma-evals", type=int, default=900)
    ap.add_argument("--multistart", type=int, default=3)
    a = ap.parse_args()
    run_headline(seed=a.seed, bootstrap_B=a.bootstrap, cma_evals=a.cma_evals, multistart=a.multistart)
