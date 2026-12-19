# SO-101 model audit (before any identification)

A system-identification fit will happily absorb model errors into the wrong parameters, so the
pinned model was audited first. Source: `mujoco_menagerie/robotstudio_so101` @ `c78175e`
(Apache-2.0), derived from TheRobotStudio `so101_new_calib.xml` (see `models/so101/SOURCE.md`).
All numbers below come from the compiled model (`MuJoCo 4.2.0`); the script is in the git history of
this file's commit and every check is also covered by `tests/test_parity.py`.

## 1. Joints: axes, order, limits

| joint | axis (body frame) | range [deg] | notes |
|---|---|---|---|
| shoulder_pan | +z | −110 … 110 | |
| shoulder_lift | +z | −100 … 100 | positive = forearm toward the table |
| elbow_flex | +z | −96.8 … 96.8 | upstream applies a 5° calibration inset |
| wrist_flex | +z | −95 … 95 | |
| wrist_roll | +z | −157.2 … 162.8 | asymmetric, matches upstream changelog fix (2026-09-27) |
| gripper | +z | −10 … 100 | excluded from the dynamic fit (§5.5 of the context) |

All joints sit at their body origin (`jnt_pos = 0`), which makes a 1:1 URDF export possible.
**Verify on hardware:** sign conventions vs LeRobot's calibration (`so101_follower` calibration file)
and the range ends. Software limits used everywhere are the model limits inset by 5°.

## 2. Masses and inertias

| link | mass [kg] | principal inertia [kg·m²] | positive-definite | triangle inequality |
|---|---|---|---|---|
| base | 0.1470 | 1.36e-4, 1.32e-4, 1.13e-4 | yes | yes |
| shoulder | 0.1000 | 8.38e-5, 8.10e-5, 2.40e-5 | yes | yes |
| upper_arm | 0.1030 | 1.51e-4, 1.42e-4, 3.72e-5 | yes | yes |
| lower_arm | 0.1040 | 1.60e-4, 1.45e-4, 2.83e-5 | yes | yes |
| wrist | 0.0790 | 3.68e-5, 2.74e-5, 1.89e-5 | yes | yes |
| gripper | 0.0870 | 4.34e-5, 3.77e-5, 2.43e-5 | yes | yes |
| camera_mount | 0.0134 | 5.43e-6, 4.24e-6, 1.37e-6 | yes | yes |
| moving_jaw | 0.0120 | 6.64e-6, 5.29e-6, 1.87e-6 | yes | yes |
| **total** | **0.645** | | | |

Plausibility: each moving link carries one STS3215 servo. The STS3215 is on the order of 55–60 g
(**verify** on the datasheet / a scale), so ~0.08–0.10 kg per link including 3D-printed parts is
plausible. **Verify on hardware:** weigh the assembled arm (expected ≈ 0.65 kg excluding the clamp).

## 3. Kinematics (joint-origin distances at q = 0)

| segment | length [mm] |
|---|---|
| shoulder → upper_arm (lift axis) | 64.8 |
| upper_arm → lower_arm (elbow axis) | 116.0 |
| lower_arm → wrist (wrist-flex axis) | 135.0 |
| wrist → gripper (roll body) | 63.7 |
| reach, lift axis → gripper frame | 347.7 |

**Verify on hardware** with calipers; record differences here. The static calibration (§5.4) can
optionally fit link-length corrections if they exceed ~1 mm.

## 4. Actuators: what the model says the servo is

Every arm joint uses class `sts3215`: a MuJoCo **position** actuator `kp = 998.22 N·m/rad`,
`kv = 2.731 N·m·s/rad`, `forcerange ±2.94 N·m`, plus joint `damping 0.60`, `frictionloss 0.052`,
`armature 0.028`. The upstream comment says the gains were derived assuming servo P-gain 16 and are not
a 1:1 map of the LeRobot gains. Consequences that shaped this project:

1. **The servo is torque-saturated almost all the time.** The linear band is
   `tau_max / kp = 2.94 / 998 = 0.0029 rad ≈ 0.17°`. Any move larger than that runs at the force
   limit, so motion is governed by `tau_max`, armature, damping and gravity, not by kp.
2. **kp is nearly invisible to 100 Hz position data.** Steady-state gravity sag is
   `tau_g / kp ≈ 0.46 / 998 ≈ 0.03°`, a third of one encoder tick (0.088°). The linear-region natural
   frequency `sqrt(kp / I) ≈ 26 Hz` is above half the 100 Hz sample rate's useful band.
3. **Armature dominates the inertia** (diagonal of M(q) at the centre pose, armature included):

   | joint | M_jj [kg·m²] | armature share |
   |---|---|---|
   | shoulder_pan | 0.0356 | 79 % |
   | shoulder_lift | 0.0364 | 77 % |
   | elbow_flex | 0.0367 | 76 % |
   | wrist_flex | 0.0291 | 96 % |
   | wrist_roll | 0.0281 | 99.6 % |

   On wrist_roll the link's own inertia is negligible, so scaling {armature, damping, friction, tau_max}
   by a common factor leaves saturated motion unchanged. Only ratios are identifiable there unless the
   linear region (kp) is excited. The Phase A identifiability analysis confirms this (DECISIONS D-09).
4. **Max speed** at saturation is `tau_max / damping ≈ 4.9 rad/s ≈ 280°/s`, consistent with the
   STS3215 no-load speed class (**verify**: ~0.22 s/60° at 12 V).
5. `kv` (actuator velocity gain) and joint `damping` act identically while unsaturated; they differ
   only in that `kv` is clipped by `forcerange` and damping is not. `kv` is kept at nominal and
   damping is identified (D-05).

## 5. Simulation options

Upstream uses `implicitfast` at `timestep = 5 ms`. This project runs the identifier at **0.5 ms**
after the convergence study (`reports/timestep_convergence.md`); 2 ms and 5 ms were rejected (D-07).
Contacts are disabled for fitting rollouts and enabled (table + self-collision) for safety checks.

## 6. Open items for hardware (Phase B)

- [ ] servo variant / gear ratio per joint on the actual follower (armature ∝ ratio²)
- [ ] weigh links, caliper link lengths, update §2–§3
- [ ] joint sign conventions and zero vs LeRobot calibration
- [ ] encoder resolution (12-bit, 4096 ticks/rev assumed) and register map (`hardware/feetech.py`)
