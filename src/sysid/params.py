"""Parameter sets for the SO-101 servo/joint model.

A ``ParamSet`` holds physical values. A ``ParamSpace`` maps a chosen subset of them to
an O(1) decision vector ``x`` for the optimiser:

* positive parameters (kp, damping, frictionloss, armature, tau_max): x = log(theta / theta_nominal)
* signed / near-zero parameters (q0_offset, delay_s): x = (theta - theta_nominal) / scale

Log-space keeps positivity without hard constraints and makes parameters that span
orders of magnitude equally well-conditioned; dividing by nominal makes every decision
variable O(1) so finite-difference steps and the trust region mean the same thing for
every parameter.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

ARM_JOINTS: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ALL_JOINTS: tuple[str, ...] = ARM_JOINTS + ("gripper",)
N_ARM = len(ARM_JOINTS)

# Per-joint parameter kinds that the identifier may fit.
JOINT_KINDS: tuple[str, ...] = ("kp", "damping", "frictionloss", "armature", "tau_max", "q0_offset")
POSITIVE_KINDS = {"kp", "damping", "frictionloss", "armature", "tau_max", "kv"}
# Linear-scale parameters and their normalisation scale.
LINEAR_SCALE = {"q0_offset": np.deg2rad(1.0), "delay_s": 0.010}

# Bounds. Log-space bounds are multiplicative factors about nominal; linear bounds are absolute.
LOG_BOUNDS = {
    "kp": (0.1, 10.0),
    "damping": (0.05, 20.0),
    "frictionloss": (0.01, 20.0),
    "armature": (0.05, 20.0),
    "tau_max": (0.25, 4.0),
    "kv": (0.1, 10.0),
}
LINEAR_BOUNDS = {"q0_offset": (-np.deg2rad(5.0), np.deg2rad(5.0)), "delay_s": (0.0, 0.060)}


@dataclass
class ParamSet:
    """Physical parameters of the 5 arm joints (+ global latency). SI units, radians."""

    kp: np.ndarray            # N·m/rad   position-loop stiffness (MuJoCo position actuator kp)
    kv: np.ndarray            # N·m·s/rad actuator velocity gain (structurally confounded with damping)
    damping: np.ndarray       # N·m·s/rad joint viscous damping
    frictionloss: np.ndarray  # N·m       joint Coulomb friction
    armature: np.ndarray      # kg·m²     reflected rotor inertia
    tau_max: np.ndarray       # N·m       actuator force saturation (stall torque)
    q0_offset: np.ndarray     # rad       encoder zero error: q_measured = q_true + q0_offset
    delay_s: float = 0.0      # s         command-to-motion latency

    def __post_init__(self) -> None:
        for f in ("kp", "kv", "damping", "frictionloss", "armature", "tau_max", "q0_offset"):
            arr = np.asarray(getattr(self, f), dtype=float).reshape(-1)
            if arr.size == 1:
                arr = np.full(N_ARM, float(arr[0]))
            if arr.size != N_ARM:
                raise ValueError(f"{f} must have {N_ARM} entries, got {arr.size}")
            setattr(self, f, arr.copy())
        self.delay_s = float(self.delay_s)

    # ---- access by flat name, e.g. "kp[shoulder_pan]" or "delay_s" ----
    def get(self, name: str) -> float:
        kind, j = split_name(name)
        if j is None:
            return float(getattr(self, kind))
        return float(getattr(self, kind)[j])

    def set(self, name: str, value: float) -> None:
        kind, j = split_name(name)
        if j is None:
            setattr(self, kind, float(value))
        else:
            getattr(self, kind)[j] = float(value)

    def copy(self) -> "ParamSet":
        return copy.deepcopy(self)

    def to_dict(self) -> dict:
        out = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if isinstance(v, np.ndarray):
                out[f.name] = {j: float(x) for j, x in zip(ARM_JOINTS, v)}
            else:
                out[f.name] = float(v)
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "ParamSet":
        kw = {}
        for f in dataclasses.fields(cls):
            v = d[f.name]
            if isinstance(v, dict):
                kw[f.name] = np.array([float(v[j]) for j in ARM_JOINTS])
            else:
                kw[f.name] = v
        return cls(**kw)


def split_name(name: str) -> tuple[str, int | None]:
    if "[" not in name:
        return name, None
    kind, rest = name.split("[", 1)
    return kind, ARM_JOINTS.index(rest.rstrip("]"))


def joint_param_names(kinds: Iterable[str], joints: Iterable[str] = ARM_JOINTS) -> list[str]:
    joints = list(joints)
    return [f"{k}[{j}]" for j in joints for k in kinds]


def nominal_params() -> ParamSet:
    """Nominal values from the pinned menagerie MJCF (class ``sts3215``), zero offsets, zero delay.

    The identifier starts here. These are the values a user gets from the CAD/menagerie model.
    """
    return ParamSet(
        kp=998.22, kv=2.731, damping=0.60, frictionloss=0.052, armature=0.028, tau_max=2.94,
        q0_offset=0.0, delay_s=0.0,
    )


@dataclass
class ParamSpace:
    """The free parameters of a fit and the transform to/from the decision vector x."""

    names: list[str]
    nominal: ParamSet
    fixed: ParamSet | None = None   # values for parameters that are not free (default: nominal)

    def __post_init__(self) -> None:
        if self.fixed is None:
            self.fixed = self.nominal.copy()
        self.kinds = [split_name(n)[0] for n in self.names]

    @property
    def n(self) -> int:
        return len(self.names)

    def is_log(self, i: int) -> bool:
        return self.kinds[i] in POSITIVE_KINDS

    def to_x(self, p: ParamSet) -> np.ndarray:
        x = np.empty(self.n)
        for i, (name, kind) in enumerate(zip(self.names, self.kinds)):
            v, v0 = p.get(name), self.nominal.get(name)
            x[i] = np.log(v / v0) if kind in POSITIVE_KINDS else (v - v0) / LINEAR_SCALE[kind]
        return x

    def from_x(self, x: np.ndarray) -> ParamSet:
        p = self.fixed.copy()
        for i, (name, kind) in enumerate(zip(self.names, self.kinds)):
            v0 = self.nominal.get(name)
            p.set(name, v0 * np.exp(x[i]) if kind in POSITIVE_KINDS else v0 + x[i] * LINEAR_SCALE[kind])
        return p

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = np.empty(self.n), np.empty(self.n)
        for i, (name, kind) in enumerate(zip(self.names, self.kinds)):
            if kind in POSITIVE_KINDS:
                a, b = LOG_BOUNDS[kind]
                lo[i], hi[i] = np.log(a), np.log(b)
            else:
                v0 = self.nominal.get(name)
                a, b = LINEAR_BOUNDS[kind]
                lo[i], hi[i] = (a - v0) / LINEAR_SCALE[kind], (b - v0) / LINEAR_SCALE[kind]
        return lo, hi

    def clip(self, x: np.ndarray, margin: float = 1e-6) -> np.ndarray:
        lo, hi = self.bounds()
        return np.clip(x, lo + margin, hi - margin)


# ---------------------------------------------------------------- YAML IO with uncertainty
@dataclass
class FitRecord:
    """A fitted parameter set plus its provenance and uncertainty, for export."""

    params: ParamSet
    free: list[str]
    ci95: dict[str, tuple[float, float]] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def to_yaml(self, path: str | Path) -> None:
        doc = {
            "meta": self.meta,
            "params": self.params.to_dict(),
            "free_parameters": list(self.free),
            "ci95": {k: [float(a), float(b)] for k, (a, b) in self.ci95.items()},
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(doc, sort_keys=False))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FitRecord":
        doc = yaml.safe_load(Path(path).read_text())
        return cls(
            params=ParamSet.from_dict(doc["params"]),
            free=list(doc.get("free_parameters", [])),
            ci95={k: tuple(v) for k, v in (doc.get("ci95") or {}).items()},
            meta=doc.get("meta", {}),
        )
