#!/bin/zsh
# Full regeneration in dependency order; each step logs to reports/<step>.log.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src
step() { echo "[$(date +%H:%M:%S)] $1"; shift; "$@"; }
[[ -f reports/excitation/optimised_coeffs.npz ]] || step excite uv run python -u -m sysid.cli excite > reports/excite.log 2>&1
step phase-a  uv run python -u -m sysid.cli phase-a       > reports/phase_a/run.log 2>&1
step timestep uv run python -u -m sysid.cli timestep      > reports/timestep.log 2>&1
step parity   uv run python -u -m sysid.cli parity        > reports/parity.log 2>&1
step diagnose uv run python -u scripts/diagnose_examples.py > reports/diagnose.log 2>&1
step grid     uv run python -u -m sysid.cli grid          > reports/grid.log 2>&1
echo "[$(date +%H:%M:%S)] ALL_DONE"
