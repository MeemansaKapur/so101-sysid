# All targets run with PYTHONPATH=src (see DECISIONS.md D-15 for why).
PY := PYTHONPATH=src uv run python -u
SYSID := PYTHONPATH=src uv run python -u -m sysid.cli

.PHONY: setup test test-fast safety timestep excite phase-a grid grid-report parity reproduce reproduce-quick

setup:            ## install the locked environment
	uv sync

test:             ## full test suite (~40 s)
	PYTHONPATH=src uv run pytest -q

test-fast:
	PYTHONPATH=src uv run pytest -q -k "not recovery"

safety:           ## simulate every designed trajectory with table + self collision
	$(SYSID) safety

timestep:         ## reports/timestep_convergence.*
	$(SYSID) timestep

excite:           ## reports/excitation/*  (optimised vs random Fourier excitation)
	$(SYSID) excite

phase-a:          ## reports/phase_a/*, models/so101/*identified*  (~45 min on 10 cores)
	$(SYSID) phase-a

grid:             ## reports/grid/*  (resumable, ~1.5-2 h)
	$(SYSID) grid

grid-report:      ## rebuild grid tables/figures from grid.jsonl only
	$(SYSID) grid-report

parity:           ## reports/parity/*  (needs phase-a outputs)
	$(SYSID) parity

reproduce:        ## everything, in dependency order
	$(SYSID) reproduce

reproduce-quick:  ## smoke version of everything (~15 min)
	$(SYSID) reproduce --quick
