# Phase A experiment grid

One factor at a time around the baseline; a fresh hidden truth per seed. *Identifiable* = relative 95 % CI (window-clustered sandwich) < 100 % (delay: < ±5 ms). Coverage is over identifiable parameters.

| condition | seeds | data [s] | kp err | damping err | friction err | armature err | tau_max err | delay err | identifiable within ±10 % | ... or inside CI | coverage naive / corrected | held-out RMSE nominal → identified (oracle) [deg] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inverse crime (same class, no noise) | 5.0 | 120 | 0.3% (100% id.) | 0.9% (100% id.) | 6.5% (96% id.) | 1.0% (100% id.) | 0.8% (100% id.) | 0.0% (100% id.) | 83% | 84% | 6% / 36% | 0.179 → 0.001 (0.000) |
| no noise, unmodelled on | 5.0 | 120 | 58.3% (84% id.) | 23.1% (64% id.) | 87.0% (12% id.) | 15.2% (64% id.) | 15.4% (68% id.) | 11.3% (100% id.) | 21% | 56% | 23% / 56% | 0.377 → 0.321 (0.321) |
| baseline: noise x1, unmodelled on, 2 min | 5.0 | 120 | 60.0% (88% id.) | 33.4% (64% id.) | 93.0% (12% id.) | 21.3% (68% id.) | 18.9% (72% id.) | 6.4% (100% id.) | 20% | 52% | 20% / 49% | 0.381 → 0.325 (0.325) |
| noise x3, unmodelled on | 5.0 | 120 | 57.4% (84% id.) | 28.4% (64% id.) | 86.7% (12% id.) | 19.9% (76% id.) | 13.1% (76% id.) | 9.9% (80% id.) | 21% | 61% | 35% / 60% | 0.401 → 0.348 (0.348) |
| noise x1, unmodelled OFF | 5.0 | 120 | 2.0% (100% id.) | 3.0% (100% id.) | 41.5% (76% id.) | 3.9% (100% id.) | 3.6% (100% id.) | 0.3% (100% id.) | 69% | 74% | 48% / 53% | 0.186 → 0.051 (0.051) |
| 30 s of data | 5.0 | 30 | 65.1% (72% id.) | 17.4% (8% id.) | 82.5% (4% id.) | 21.1% (12% id.) | 14.2% (12% id.) | 9.8% (100% id.) | 28% | 47% | 22% / 44% | 0.381 → 0.333 (0.325) |
| 8 min of data | 5.0 | 481 | 41.7% (100% id.) | 19.5% (88% id.) | 86.8% (8% id.) | 23.1% (88% id.) | 20.1% (96% id.) | 8.6% (100% id.) | 19% | 40% | 13% / 38% | 0.381 → 0.323 (0.325) |
| steps only | 5.0 | 175 | 115.3% (100% id.) | 18.8% (96% id.) | 72.1% (56% id.) | 15.0% (100% id.) | 16.7% (96% id.) | 16.8% (100% id.) | 25% | 41% | 6% / 31% | 0.381 → 0.325 (0.325) |
| chirps only | 5.0 | 80 | 77.3% (72% id.) | 85.1% (16% id.) | 90.3% (32% id.) | 74.0% (68% id.) | 35.3% (20% id.) | 85.9% (100% id.) | 5% | 21% | 16% / 21% | 0.381 → 0.322 (0.325) |
| random Fourier (43 s) | 5.0 | 43 | 59.7% (44% id.) | 91.9% (4% id.) | 49.7% (8% id.) | 50.7% (0% id.) | 26.6% (0% id.) | 26.5% (60% id.) | 12% | 18% | 24% / 18% | 0.381 → 0.322 (0.325) |
| optimised Fourier (43 s) | 5.0 | 41 | 65.0% (64% id.) | 78.6% (20% id.) | 49.6% (20% id.) | 60.6% (28% id.) | 38.4% (36% id.) | 33.9% (80% id.) | 7% | 24% | 13% / 24% | 0.381 → 0.326 (0.325) |

Errors are medians of |relative error| over 5 joints × seeds; '(x% id.)' = share of those parameters classed identifiable.
