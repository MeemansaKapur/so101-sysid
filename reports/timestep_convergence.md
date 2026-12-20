# Timestep convergence

Reference: 0.125 ms implicitfast. Criterion: RMS trajectory error < 0.1 x the identified model's held-out RMSE (0.292 deg) = **0.0292 deg**.

| dt [ms] | RMS [deg] | p99 [deg] | max [deg] | passes |
|---|---|---|---|---|
| 4 | 0.0409 | 0.195 | 0.825 | no |
| 2 | 0.0167 | 0.081 | 0.302 | yes |
| 1 | 0.0079 | 0.039 | 0.130 | yes |
| 0.5 | 0.0034 | 0.017 | 0.048 | yes |
| 0.25 | 0.0011 | 0.006 | 0.015 | yes |

Chosen identifier timestep: **0.5 ms** (passes). 2 ms was the initial choice and was rejected even where it passes the RMS criterion: its worst-case error is several times larger, and torque-saturation switching becomes quantised to the step grid at 2 ms (the servo crosses its ±0.17 deg linear band in under one step), which made finite-difference gradients inconsistent (gradient components changed by >3x between FD steps 1e-2 and 1e-4) and stalled the trust-region solver. See DECISIONS.md D-07.
