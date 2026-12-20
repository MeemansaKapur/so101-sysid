# Decision log

Each entry: what was decided, why, what was rejected, and the evidence. Entries marked
*(changed during build)* record a plan from the context file that was replaced after measurement.

## D-01 Model source: menagerie `robotstudio_so101`, pinned, never edited in place
Pinned at commit `c78175e` with license and changelog (`models/so101/SOURCE.md`). All changes are
applied in code (`model.py`, MjSpec / MjModel fields), so the delta to upstream is reviewable.
*Rejected:* depending on a moving upstream; hand-editing the XML.

## D-02 Phases done: A (sim-to-sim) and C-substitute (cross-engine parity). B not done.
No SO-101 hardware and no RTX GPU on the build machine (Apple M4 laptop). Phase A is complete
with a hidden truth built to avoid the inverse crime. Phase C layers L1–L5 run against **pinocchio**
(an independent rigid-body engine) and **MuJoCo's URDF importer**; the Isaac Sim script and the
MuJoCo→PhysX mapping are written but not executed. The hardware layer (`hardware/`) is implemented
and tested against a fake bus backed by the truth simulator, but never ran on a robot.

## D-03 Hidden truth outside the identifier's model class
Backlash as a hidden series hinge (±0.25°) with the servo loop closed on the *output* angle;
firmware dead zone (1.5 ticks); latency jitter ±3 ms; RK4 at 0.25 ms (identifier: implicitfast
0.5 ms); ±10 % link masses/inertias; per-joint read skew; timestamp jitter; Gaussian noise (0.5 tick);
12-bit quantisation; 0.3 % dropped reads. True parameters drawn log-uniformly about nominal per seed.
*Why hidden-joint backlash, not a command-hysteresis wrapper:* it also produces load-dependent lost
motion and the hunting a real gearbox shows.
*Evidence that forced the dead zone* *(changed during build)*: with backlash alone, the unloaded joints
(pan, wrist roll) limit-cycled at 1.3° peak-to-peak at rest, gravity-loaded joints did not. Real
STS firmware has dead-zone registers that prevent this; adding a 1.5-tick dead zone removed the
hunting (static error 0.1°).

## D-04 Output error on short windows (multiple shooting), weighted, weak prior
As planned in the context: OE, 1.5 s windows reset to measured position and a velocity estimate,
residuals whitened by per-joint noise σ (estimated from quasi-static segments, floored at the
quantisation σ = tick/√12), prior λ = 1 in normalised log space (a Gaussian prior with σ = 1, i.e.
a factor e about nominal). Equation error is not used.
*(changed during build)* The window-reset velocity uses a **5-point** Savitzky–Golay derivative, not 11:
with 11 points the bias at step transients alone produced a cost of 11 425 at the *true* parameters
(ideal data); with 5 points, 318 (36× lower), at an acceptable noise cost.

## D-05 Parameter set
Per arm joint: kp, damping, frictionloss, armature, tau_max (25) + global delay = 26 dynamic
parameters. `kv` fixed at nominal: it equals joint damping while unsaturated (MODEL_AUDIT §4.5).
q0 offsets: separate static calibration (D-10), held fixed in the dynamic fit.

## D-06 Delay: continuous through a phase-shifted simulation grid *(changed during build)*
The context planned to identify the delay first and freeze it. Implemented instead: delay is a free
global parameter in stages 2–3, initialised by command/measurement velocity cross-correlation.
Making it a *usable* free parameter needed a fix. Averaging a step's control over the delayed command
does not act like a time shift for a saturating servo (a half-blended target still saturates), so
the cost was a 2 ms staircase in the delay (scan: non-monotone, e.g. 75 612 → 69 584 → … around
the minimum). Each window's grid is now shifted by `delay mod dt`, so every delayed command switch lands
on a step boundary (exact for a regular bus clock). After the fix the scan is a clean parabola with its
minimum at the truth. The identifiability analysis then *measures* delay's correlation with kp/damping
instead of assuming it.

## D-07 Identifier timestep 0.5 ms *(changed during build)*
Planned: 2 ms. The convergence study (`reports/timestep_convergence.md`) shows 2 ms *passes* the RMS
criterion (RMS 0.017° vs a 0.029° threshold = 0.1× the identified model's held-out RMSE), but its
worst-case error is 0.30°. The decisive problem was gradients, not RMS. At 2 ms the servo crosses its
±0.17° linear band in less than one step, so torque-saturation switching is quantised to the step grid.
On the elbow problem, finite-difference gradient components changed by >3× between FD steps 1e-2 and 1e-4.
The trust-region solver stalled even when started 0.1 (log units) from the truth (cost 2 851 vs 8 at the
truth). At 0.5 ms the gradient is consistent across FD steps (−58.6k / −58.1k / −56.5k), trf converges
to within 1 % from truth+0.1, and the RMS error vs reference is 0.003°. Cost: 4× more simulation,
affordable at ~2.8 M steps/s batched.

## D-08 Optimiser: staged trf + multistart, CMA-ES as a check
Stage 2 per joint (only that joint's residuals scored: the others still carry nominal parameters),
stage 3 all 26 jointly, stage 4 prune + refit. Finite-difference Jacobians, all perturbed parameter sets
rolled out in one batched `mujoco.rollout` call. CMA-ES on each per-joint problem checks for missed basins.
*Evidence* *(changed during build)*: before D-07, CMA-ES reached the truth from nominal (elbow error ≈ 0) while
trf with 9 starts never did. After D-07, trf is the primary method again; CMA is retained as the check.
*Rejected:* MJX / differentiable simulation (gradients through dry friction and clipping are uninformative;
FD on 26 parameters costs ~13 s per Jacobian here).

## D-09 Uncertainty and pruning *(changed during build)*
**CIs.** Naive Jacobian covariance, plus a **window-clustered sandwich** covariance (robust to any
within-window correlation; windows assumed independent), plus a moving-block bootstrap (1.5 s windows
resampled within each trajectory). The first robust attempt inflated the naive CIs by the integrated
autocorrelation time of the residuals. On the real residuals it returned τ = 1.0 (no correction) because
the residuals ring at the servo's ~26 Hz and the ACF sum cancels. It was replaced, and the replacement is
unit-tested (`tests/test_identifiability.py`: naive coverage < 60 %, sandwich 88–99 % on a clustered
linear model).
**Pruning.** The context proposed "rel. CI > 100 % **or** |corr| > 0.95". Measured on S1-val
(same-day held-out tasks) in the final run: none / CI-only / CI + |corr| > 0.995 / CI + |corr| > 0.95 give
held-out RMSE 0.3127 / 0.3157 / 0.3157 / 0.3161° (first run: 0.3128 / 0.3128 / 0.3128 / 0.3129°). The
spread is ≤ 1 %, so prediction is insensitive to the rule. The rule used is
**CI-only**: fix to nominal only the parameters the data cannot determine individually. Correlated pairs
are still determined jointly, and fixing one of them to nominal would only move its error into the
reported value. The comparison is re-run and recorded on every headline run
(`summary.json → pruning_selection`); CI-only is overridden only if it is > 2 % worse than the best rule.
S2 is never used for this. In the final run CI-only fixed 8 parameters: all five frictionloss values and,
because pan is down-weighted by its backlash wander (D-09b), pan's damping, armature and tau_max
(rel. CI 324–459 %).

## D-09b Noise weights from all-joints-static segments *(changed during build)*
The first estimator used segments where only joint j was commanded still. Other joints moving then
shake joint j through its gear play, and it over-estimated σ by 4–7× (pan 0.36°, elbow 0.32° vs
~0.05° true). Now *every* joint must be still, and a linear trend is removed. Lift, elbow and wrist flex
give 0.052–0.057° (sensor noise 0.044° + quantisation 0.025°). Pan and wrist roll still give 0.35° / 0.23°
because they are unloaded and genuinely wander inside the backlash at rest. That variance is real and
repeatable, so down-weighting those joints is correct, but it is *process* noise, not sensor noise.

## D-10 Zero offsets from a static calibration with a base reference
20 static poses, tag pose on the gripper (σ = 1 mm, 0.5°), fit q0 offsets by FK. *Finding:* with
camera-only observations (unknown camera→base transform) the **shoulder_pan offset is structurally
unobservable**: a pan offset is a rotation of the whole arm about base z, which the unknown camera yaw
absorbs (zero singular value; pan error 3.7° in the demo). A second tag on the base removes the symmetry:
errors 0.03 / 0.01 / 0.24 / 0.43 / 0.09°, four of five inside their 95 % CI (wrist_flex 0.43° vs ±0.37°).

## D-11 Data splits by session and trajectory; S2 never used for decisions
S1-train (excitation mix), S1-val (task-like pick-and-place at 0.6×/1×/1.6× speed; model selection only),
S1-payload (50 g known payload), S2-test (different day: drifted truth, lower friction and gain, +1 ms
latency).

## D-12 Validator false positive fixed *(changed during build)*
V-FRAME-01 initially used the cross-correlation **peak** as the action→state lookahead. On large steps the
velocity response is a ~150 ms pulse, so the peak measures response time and the validator rejected
valid logs. It now uses the half-max onset, which tracks transport delay.

## D-13 Trajectory designs adjusted by the safety checker *(changed during build)*
The first designs failed the simulated safety check. Downward large steps on shoulder_lift/elbow put
the jaw into the table, chirps exceeded the acceleration cap, and random static-hold poses collided.
Fixed by asymmetric step amplitudes (down: 10/16/22°, up: 15/25/40°), chirps 2.5° to 5 Hz,
distance-scaled move times, and an EE-height check on random poses. One random Fourier seed (s10)
is still rejected, as intended. Step families may reach servo top speed (330°/s cap); everything else
is capped at 180°/s.

## D-14 Cross-engine parity substitutes
See D-02. Pinocchio's ABA has no constraint-based dry friction, so its servo model uses `f·tanh(v/0.02)`.
That's a semantic difference of exactly the kind that makes Isaac parity a modelling problem.
Re-identification of pinocchio's friction/damping against the identified MuJoCo model demonstrates the
procedure.

## D-15 Platform quirk: hidden `.pth` files on macOS
Python ≥ 3.12.x skips `.pth` files with the UF_HIDDEN flag, and this machine re-sets that flag on files in
`.venv` (cloud-synced Desktop). It breaks the editable install and pinocchio's `cmeel` hook. Workaround:
`src/sitecustomize.py` processes hidden `.pth` files; every command runs with `PYTHONPATH=src`
(Makefile).

## D-16 Diagnostics: limit-cycle detector *(changed during build)*
The first `diagnose` page for the identified model said "no flags", although its residual autocorrelation
plainly oscillated. Added a spectral-peak check: > 25 % of residual power within ±1 Hz of a peak above 5 Hz
(above the commanded-motion band) = a limit cycle the model lacks. Without the 5 Hz floor it fired falsely
on the nominal model's 1.2–1.6 Hz motion-band errors. Now: nominal → friction/timing flags + limit cycle;
identified → friction/timing flags gone, only the ~17 Hz limit cycle and reversal (backlash) errors remain,
which are exactly the effects hidden in the truth simulator.

## D-17 Compute
The headline (8 min of training data at 0.5 ms, 4-start stage 2, four pruning variants, 5 × 909-eval CMA-ES,
20 bootstrap refits) took 4 589 s on the first run and 26 769 s on the final run on a 10-core Apple M4. The
slow final run is unexplained (no sleep events in the power log; probably thermal/background throttling
overnight), so these wall times are not a benchmark. The grid (55 fits) and the rest of the chain followed.
