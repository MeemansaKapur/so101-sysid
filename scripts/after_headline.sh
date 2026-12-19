#!/bin/zsh
# Runs every study that depends on the Phase A headline, in order. Logs to reports/*.log
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src
uv run python -u -m sysid.cli excite        > reports/excite.log 2>&1
uv run python -u -m sysid.cli timestep      > reports/timestep.log 2>&1
uv run python -u -m sysid.cli parity        > reports/parity.log 2>&1
uv run python -u scripts/diagnose_examples.py > reports/diagnose.log 2>&1
uv run python -u -m sysid.cli grid          > reports/grid.log 2>&1
echo ALL_DONE >> reports/grid.log
