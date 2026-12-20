# so101-sysid: system identification & sim-to-real fidelity for the SO-101 arm

A simulator is only useful for evaluating robot policies if it behaves like the robot. This project
takes the SO-101 (5-DoF + gripper, STS3215 serial-bus servos), builds a MuJoCo model, and
**identifies the dynamics the CAD model gets wrong**: servo gain, viscous and Coulomb friction,
reflected rotor inertia, torque saturation, command latency and encoder zero offsets. It uses designed
excitation and a windowed output-error fit. It then **quantifies sim-vs-"real" error before and after**
on held-out task-like motions, including a different-day session, in joint degrees and end-effector
millimetres. The method is validated against a **hidden-truth simulator built to avoid the inverse
crime**, and the asset is checked for **cross-engine parity** layer by layer.

## What was done (and what was not)

| Phase | Status |
|---|---|
| **A: sim-to-sim with hidden truth** | **Done.** Headline run + 55-fit experiment grid (11 conditions × 5 seeds) |
| **B: real SO-101 hardware** | **Not done: no arm available.** Hardware layer (Feetech bus, logger, watchdog, safety protocol) is implemented and tested against a fake bus driven by the truth simulator; it has never run on a robot. |
| **C: Isaac Sim parity** | **Substituted.** Isaac needs an RTX GPU (build machine: Apple M4). Layers L1–L5 run against **pinocchio** (independent engine) and **MuJoCo's URDF importer**; the headless Isaac script + MuJoCo→PhysX mapping are written, not executed. |
| Extension: bimanual mounting study | Done |

Everything that says "real" or "measured" below means **the hidden-truth simulator**, not hardware.

## Headline results (Phase A, seed 0)

Truth: parameters drawn around nominal + effects the identifier cannot represent: gear backlash
(±0.25°, servo loop closed on the output shaft), firmware dead zone, ±3 ms latency jitter, RK4 at
0.25 ms vs the identifier's implicitfast at 0.5 ms, ±10 % link inertials, 12-bit quantisation,
noise, dropped reads. Training: 8 min of excitation (24 trajectories). All numbers are open-loop replays
of whole held-out trajectories.

| Held-out set | Joint RMSE [deg]: nominal → identified (oracle*) | EE error p95 vs ground truth [mm]: nominal → +calibration → identified |
|---|---|---|
| S1-val: pick-and-place at 0.6×/1×/1.6× speed | 0.442 → **0.316** (0.316) | 6.66 → 5.90 → **5.25** |
| S1-payload: 50 g in the gripper (outside training) | 0.426 → **0.292** (0.291) | 6.54 → 5.38 → **4.33** |
| **S2: different day** (warmer gearbox, lower supply, +1 ms latency) | 0.432 → **0.290** (0.291) | 6.95 → 5.96 → **4.95** |

\*Oracle = the *true* parameters inside the identifier's model class: the best any fit of this model can
do. **The identified model reaches the oracle on every held-out set.** The remaining ~0.29° is unmodelled
backlash and dead-zone behaviour, confirmed by the residual diagnostics. Tracking lag improves from
−18.4 ms to −2.5 ms. Delay: true 15.9 ms, cross-correlation guess 20.7 ms, identified 13.3 ms.

![held-out RMSE](reports/phase_a/heldout_rmse.png)
![held-out trace](reports/phase_a/heldout_trace_S2.png)

### Success criteria (from the context file §2) vs outcome

| Criterion | Outcome |
|---|---|
| Sim-to-sim: every identifiable parameter within ±10 % or within its 95 % CI | **Met only without unmodelled effects.** Inverse crime: median error 0.3–1 % (kp, damping, armature, tau_max, delay), held-out RMSE 0.001°. Sensor noise only: 2–4 %. **With backlash/dead zone/jitter: not met:** only 52 % of identifiable parameters are within ±10 % or their CI (grid baseline); kp is biased −31 … −80 % (headline) and 58–65 % median (grid). |
| Real hardware: RMSE drops ≥ 2× | Not run on hardware. In Phase A: **1.49×** on S2, and the oracle ceiling is **1.48×**: with these unmodelled effects no parameter set of this model class can reach 2×. With sensor noise only (grid): 0.186 → 0.051°, **3.6×**. |
| Parity: FK < 1e-5 m at 1000 configs; inertials identical; dynamic divergence explained | **Met.** FK 4e-16 m, inertias to 1e-18 kg·m², M(q)/g(q) to 1e-16; passive divergence is entirely integrator-induced (see below). |
| One command regenerates every figure and table | **Met:** `make reproduce` (`sysid reproduce`). |

## Findings that matter

1. **The menagerie servo model is torque-saturated almost all the time.** kp = 998 N·m/rad with
   forcerange ±2.94 N·m gives a linear band of ±0.17°. Motion is governed by tau_max, armature, damping and
   gravity. kp is barely visible in 100 Hz position data: gravity sag is ~⅓ of an encoder tick.
   ([MODEL_AUDIT.md](MODEL_AUDIT.md))
2. **Reflected rotor inertia dominates.** Armature is 76–79 % of the effective inertia on the large joints
   and 99.6 % on wrist roll. On wrist roll that leaves only *ratios* of {armature, damping, tau_max}
   identifiable. The headline fit shows exactly this: all three ≈ 2.2× the truth together, with no loss in
   prediction. The URDF path silently drops armature (parity L3).
3. **Unmodelled effects are absorbed by kp.** With backlash + dead zone on, identified kp is 31–80 % low on
   every joint, every seed: it becomes an *effective* stiffness. Parameter values are therefore biased,
   but predictions match the oracle. "Identified parameters" and "a predictive model" are different claims,
   and this project can only support the second one when the model class is wrong.
4. **Confidence intervals do not survive model mismatch.** 95 % CIs covered the truth 33 % of the time
   (window-clustered sandwich) and 28 % (bootstrap) in the headline run. In the grid, even with sensor noise
   only, coverage was ~50 %. Bias from errors-in-variables (windows reset to *noisy* measured states) and from
   the weak prior is not variance, and no variance estimator covers it. Treat the CIs as a precision
   statement, not an accuracy one.
5. **Coulomb friction is not identifiable on this servo** (rel. CI ≥ 10⁵ % in the headline; the five weakest
   SVD directions are the five friction parameters). It is pruned to nominal.
6. **Zero offsets need a base reference.** With only an EE tag (unknown camera pose), the shoulder-pan offset is
   *structurally* unobservable: the camera yaw absorbs it (zero singular value; 3.7° error). With a base tag,
   errors are 0.01–0.43°, four of five inside their 95 % CI. Calibration alone cuts EE p50 error vs ground
   truth from 4.0 to 2.6 mm on S2.
7. **Timestep and numerics matter for the fit, not just the simulation.** At 2 ms the servo crosses its
   linear band in under one step, so saturation switching is quantised to the step grid. Finite-difference
   gradients then change by > 3× with the FD step and the trust-region solver stalls even next to the truth.
   0.5 ms fixed it. Same story for sub-step delays (fixed by shifting each window's grid by `delay mod dt`).
   ([DECISIONS.md](DECISIONS.md) D-06, D-07)

## Experiment grid: when does the method work? ([reports/grid/GRID.md](reports/grid/GRID.md))

Median |relative error| over 5 joints × 5 seeds, and held-out task RMSE (deg):

| condition | data | kp | damping | armature | tau_max | delay | RMSE nominal → identified (oracle) |
|---|---|---|---|---|---|---|---|
| inverse crime (same class, no noise) | 120 s | 0.3 % | 0.9 % | 1.0 % | 0.8 % | 0.0 % | 0.179 → 0.001 (0.000) |
| sensor noise only, unmodelled OFF | 120 s | 2.0 % | 3.0 % | 3.9 % | 3.6 % | 0.3 % | 0.186 → 0.051 (0.051) |
| **baseline**: noise + unmodelled effects | 120 s | 60 % | 33 % | 21 % | 19 % | 6.4 % | 0.381 → 0.325 (0.325) |
| no noise, unmodelled on | 120 s | 58 % | 23 % | 15 % | 15 % | 11 % | 0.377 → 0.321 (0.321) |
| 3× noise, unmodelled on | 120 s | 57 % | 28 % | 20 % | 13 % | 9.9 % | 0.401 → 0.348 (0.348) |
| 30 s of data | 30 s | 65 % | 17 % | 21 % | 14 % | 9.8 % | 0.381 → 0.333 (0.325) |
| 8 min of data | 481 s | 42 % | 20 % | 23 % | 20 % | 8.6 % | 0.381 → 0.323 (0.325) |
| steps only | 175 s | 115 % | 19 % | 15 % | 17 % | 17 % | 0.381 → 0.325 (0.325) |
| chirps only | 80 s | 77 % | 85 % | 74 % | 35 % | 86 % | 0.381 → 0.322 (0.325) |
| random Fourier | 43 s | 60 % | 92 % | 51 % | 27 % | 27 % | 0.381 → 0.322 (0.325) |
| optimised Fourier | 41 s | 65 % | 79 % | 61 % | 38 % | 34 % | 0.381 → 0.326 (0.325) |

Read across: the **unmodelled effects, not noise or data length, set the error floor**. Going from noise to
3× noise barely moves anything, while switching unmodelled effects off cuts parameter error 5–30× (kp 60 → 2 %)
and held-out RMSE 6×. More data mainly increases *how many* parameters are identifiable (damping 64 → 88 %).
Optimising the excitation lowered cond(S) **7.4×** (10^3.02 → 10^2.15, `reports/excitation/`) and raised
the identifiable share (armature 0 → 28 %, tau_max 0 → 36 %, delay 60 → 80 %). It did not lower
the error of the parameters themselves, which is bias-dominated here.

![grid held-out](reports/grid/grid_heldout.png)

## Cross-engine parity ([reports/parity/PARITY.md](reports/parity/PARITY.md))

| Layer | pinocchio | MuJoCo URDF importer |
|---|---|---|
| L1 FK, 9 frames × 1000 configs | 4.2e-16 m, 1.5e-15 rad ✔ | 3.2e-16 m ✔ |
| L2 inertials (per rigid group), M(q), g(q) | 1e-18 kg·m², M 4e-17, g 8e-16 ✔ | ✔ |
| L3 joint properties | **armature lost** (URDF has no field) | **armature lost** |
| L4 1 s gravity drop vs MuJoCo RK4 0.1 ms | 1.1e-9° (same integrator: engines agree) | – |
| L4 MuJoCo implicitfast 0.5 ms vs RK4 | 0.15° at 0.1 s, 1.2° at 0.25 s, then chaotic growth | – |
| L5 held-out replay vs identified MuJoCo | naive mapping 0.011°, **re-identified 0.005°** | – |

Pinocchio has no constraint-based dry friction (tanh stand-in), so "naive" parameter copying is a
modelling assumption. Re-identifying its friction/damping against the MuJoCo model's outputs halves the
gap. That's the procedure the Isaac run should follow (`src/sysid/parity/mapping.py` documents each
MuJoCo→PhysX quantity and why it is not a 1:1 copy).

## Residual diagnostics (`sysid diagnose`, [reports/diagnose/](reports/diagnose/))

One page per trajectory: residual vs velocity / position / temperature, autocorrelation, reversal
hysteresis, spectral peak. On the held-out S2 pick-and-place:

* **nominal model:** "residual flips sign with velocity" (friction/timing wrong) on 4 joints, strongly
  autocorrelated residuals, plus a ~17 Hz limit cycle;
* **identified model:** the friction/timing flags are gone. What remains is a **~17 Hz limit cycle** (33–77 % of
  residual power) and error concentrated after velocity reversals. Those are exactly the backlash and
  dead-zone effects hidden in the truth simulator. The tool names the unmodelled physics without being told.

## Bimanual mounting study ([reports/bimanual/](reports/bimanual/))

Two SO-101s, sweep base separation 0.15–0.70 m × toe-in −30…30°. Dual-reachable voxels (position IK in
inset limits), worse-arm manipulability, and **collision-free overlap** (handover IK in a two-arm MuJoCo
model). Without the collision term the optimum degenerates to the closest spacing: 48 % overlap, but only
3–34 % of handovers collision-free. **Recommendation: 0.35 m separation, 10° toe-out.** 26.7 % of the shared
grid is dual-reachable and 91 % of that is collision-free.

## Method

```
excitation specs (YAML-able, seeded) ──► safety.check (sim with table + self collision, limits, speed caps)
        │                                   └─ rejected designs never run (e.g. downward large steps, Fourier s10)
        ▼
truth sim / hardware logger ──► canonical Parquet logs ──► validators (time, gaps, limits, dropped reads, lookahead)
        ▼
static calibration (20 poses, EE + base tags) ──► q0 offsets (held fixed)
        ▼
stage 0 noise σ (all-joints-static segments) → stage 1 delay guess (velocity xcorr)
stage 2 per-joint trf fits, 4 starts (only that joint scored) → stage 3 joint 26-parameter fit
stage 4 identifiability (SVD, sandwich CIs) → prune undetermined → refit; CMA-ES check; window bootstrap
        ▼
open-loop held-out replay: nominal / +calibration / identified / oracle ──► metrics, Bode, EE mm, diagnostics
```

* **Output error on 1.5 s windows** (multiple shooting), whitened residuals, weak log-space prior
  (λ = 1 ≙ prior σ of a factor e). All windows × all perturbed parameter sets run as one batched
  `mujoco.rollout` call (~2.8 M steps/s on 10 cores), so a 26-parameter finite-difference Jacobian over
  8 min of data takes seconds.
* Positive parameters optimised as log(θ/θ_nominal); delay and offsets linear-scaled.
* Every decision, including the ones changed by measurements during the build, is in
  **[DECISIONS.md](DECISIONS.md)**; the model audit is in **[MODEL_AUDIT.md](MODEL_AUDIT.md)**.

## Quickstart

```bash
uv sync                      # Python 3.12, mujoco 4.2, scipy, cma, pinocchio, ...
make test                    # 24 tests, ~40 s (incl. recovery smoke test + determinism)
make safety                  # simulate every designed trajectory
make phase-a                 # headline run -> reports/phase_a/, models/so101/*identified*
make reproduce               # everything (several hours on 10 cores); make reproduce-quick for a smoke run
PYTHONPATH=src uv run python -m sysid.cli diagnose data/phase_a/S2-test/S2/pickplace_s106_v1.6.parquet \
    --params models/so101/params/so101_identified_phaseA_<date>.yaml
```

Identified parameters are exported as YAML **with CIs, bootstrap intervals, training-session IDs and the
code git SHA** (`models/so101/params/`), plus a patched MJCF that loads directly in MuJoCo
(`models/so101/so101_identified_phaseA_<date>.xml`).

macOS note: on some setups the venv's `.pth` files get the hidden flag and Python ≥ 3.12 skips them; all
Make targets set `PYTHONPATH=src`, and `src/sitecustomize.py` works around it (DECISIONS D-15).

## Repository layout

```
models/so101/          pinned menagerie MJCF + STL assets (Apache-2.0, SOURCE.md), identified YAML/MJCF
src/sysid/
  model.py params.py   pure (ParamSet → MjModel) builder; log/normalised transforms, YAML with CIs
  rollout.py           windowed batched replay, exact delayed ZOH on a phase-shifted grid
  truth_sim.py         hidden truth: backlash joint, dead zone, jitter, RK4, quantisation, noise, dropouts
  trajectories/        steps, chirps, sweeps, Fourier, holds, IK pick-and-place, excitation optimiser
  safety.py            pre-execution simulation checks + amplitude ramp
  objective.py fit.py  OE residuals, staged trf, multistart, CMA-ES check, bootstrap
  identifiability.py   SVD, naive + window-clustered sandwich covariance, pruning
  calibration.py       static offset calibration (base tag vs camera-only)
  evaluate.py diagnose.py   held-out metrics, Bode, EE error; residual diagnostics CLI
  io_canonical.py      canonical Parquet episodes + validators
  hardware/            Feetech STS3215 bus, fake bus, logger with watchdog (never ran on hardware)
  parity/              URDF export, L1–L5 vs pinocchio & URDF importer, PhysX mapping, Isaac script
  bimanual.py grid.py  mounting study; Phase A experiment grid
tests/                 24 tests (unit, safety rejection, recovery smoke test, determinism, parity, fake hardware)
reports/               generated only: phase_a/, grid/, parity/, diagnose/, excitation/, bimanual/, timestep_*
data/phase_a/          the logged Phase A sessions (canonical Parquet), so reports regenerate from logs
```

## Honest failure analysis: what the model cannot capture

| Effect (present in the truth) | Evidence | Size |
|---|---|---|
| Gear backlash + firmware dead zone | ~17 Hz limit cycle in residuals; error 2–5× larger after velocity reversals; oracle error floor | grid: oracle RMSE 0.325° with vs 0.051° without unmodelled effects ⇒ ≈ 0.32° RMS (in quadrature) is theirs |
| Latency jitter (±3 ms) | delay identified 13.3 vs 15.9 ms true; absorbed with kp | part of the kp bias |
| Coulomb friction | not identifiable on this saturated servo; pruned | invisible within the noise floor here; on hardware, check with constant-velocity sweeps |
| Thermal/voltage drift (S2) | identified model still at oracle level on S2 (0.290 vs 0.291°) | small vs backlash here; hardware will differ |
| Things the truth sim does not contain | Stribeck friction, servo speed/acceleration profiles in firmware, cable drag, base compliance | unknown until Phase B |

## JD mapping (Robotics Systems Research Scientist)

| JD bullet | Where |
|---|---|
| MuJoCo / Isaac Sim environments | `model.py`, `rollout.py`; Isaac script + mapping in `parity/` |
| Scenes, assets, configurations for manipulation | pinned SO-101 asset, scene with table, IK pick-and-place tasks, payload variant |
| **System identification of physical arms, sim accuracy vs hardware** | the whole Phase A pipeline + grid (hardware path implemented, not run) |
| Asset parity across platforms | `parity/` L1–L5, URDF export, armature-loss finding |
| Diagnostic tools for sim-to-real gaps | `sysid diagnose` (limit cycle, backlash, friction, drift flags) |
| Calibration | static zero-offset calibration, observability analysis |
| Kinematics, dynamics, transforms, control | position-servo modelling, FK/IK, M(q)/g(q) checks, delay/ZOH handling |
| Workspace/mounting studies for bimanual setups | `bimanual.py` |
