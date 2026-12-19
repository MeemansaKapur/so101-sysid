"""MuJoCo -> PhysX (Isaac Sim / Isaac Lab) parameter mapping, stated explicitly.

The two engines do not define these quantities the same way, so a "naive" 1:1 copy is a
modelling assumption, not a conversion. Every row records the assumption and what to verify.
Where semantics differ, the plan (and what ``layers.l5_actuated`` demonstrates with pinocchio as
the second engine) is to *re-identify* the target engine's parameters against the identified
MuJoCo model's outputs, then report both "naive" and "re-identified" fidelity.

**Verify** each PhysX item against the Isaac Sim / PhysX version actually used: drive and
friction semantics have changed between releases.
"""

from __future__ import annotations

import numpy as np

from ..params import ARM_JOINTS, ParamSet

MAPPING_TABLE = [
    {"mujoco": "position actuator kp (gainprm[0], biasprm[1]=-kp)",
     "physx": "articulation joint drive stiffness",
     "naive": "stiffness = kp  [N*m/rad]",
     "difference": "Isaac drives are implicit PD in the solver; MuJoCo's position actuator is an explicit force "
                   "clipped to forcerange. Same law, different numerics; saturation handled differently (maxForce).",
     "verify": "drive type (force vs acceleration), units for revolute (deg vs rad in USD!)"},
    {"mujoco": "position actuator kv (biasprm[2]=-kv) + joint damping",
     "physx": "drive damping",
     "naive": "drive damping = kv + damping",
     "difference": "PhysX drive damping acts on velocity error (target velocity 0 -> on joint velocity). MuJoCo "
                   "joint damping is passive and is NOT clipped by forcerange while kv is; lumping them is exact only "
                   "away from saturation. On this servo the arm is saturated most of the time, so this matters.",
     "verify": "whether drive damping force is included in maxForce clipping"},
    {"mujoco": "actuator forcerange (tau_max)", "physx": "drive maxForce / joint max effort",
     "naive": "maxForce = tau_max", "difference": "clips total drive force in both; see damping row",
     "verify": "per-joint effort limit applied"},
    {"mujoco": "joint frictionloss (dry friction via soft constraint)",
     "physx": "joint friction coefficient",
     "naive": "friction = frictionloss",
     "difference": "PhysX joint friction has historically been a dimensionless coefficient scaled by joint "
                   "constraint force, not a torque; newer versions add static/dynamic friction torque. Not a 1:1 map.",
     "verify": "PhysX version semantics; most likely needs re-identification"},
    {"mujoco": "joint armature (reflected rotor inertia)", "physx": "joint armature",
     "naive": "armature = armature [kg*m^2]",
     "difference": "exists in recent PhysX articulations; URDF has no field, so the URDF importer drops it "
                   "(shown in L3 with both pinocchio and MuJoCo's own importer). Must be set after import.",
     "verify": "armature attribute present on the joint after import"},
    {"mujoco": "command latency (delay_s)", "physx": "none (physics engines have no transport delay)",
     "naive": "implement as an action buffer in the env (Isaac Lab: delayed actuator / action delay)",
     "difference": "not a physics parameter", "verify": "buffer length = round(delay / control dt)"},
    {"mujoco": "q0_offset", "physx": "none", "naive": "apply in the observation/action interface",
     "difference": "calibration, not physics", "verify": "-"},
]


def naive_physx_params(p: ParamSet) -> dict:
    """Per-joint values for an Isaac articulation under the naive mapping (rad units)."""
    return {j: {"stiffness": float(p.kp[i]), "damping": float(p.kv[i] + p.damping[i]),
                "max_force": float(p.tau_max[i]), "friction": float(p.frictionloss[i]),
                "armature": float(p.armature[i]),
                "stiffness_per_deg": float(p.kp[i] * np.pi / 180.0)}  # if the USD drive is in degrees
            for i, j in enumerate(ARM_JOINTS)} | {"action_delay_s": float(p.delay_s)}


def table_markdown() -> str:
    lines = ["| MuJoCo | PhysX / Isaac | naive mapping | why it is not exact | verify |", "|---|---|---|---|---|"]
    for r in MAPPING_TABLE:
        lines.append(f"| {r['mujoco']} | {r['physx']} | {r['naive']} | {r['difference']} | {r['verify']} |")
    return "\n".join(lines)
