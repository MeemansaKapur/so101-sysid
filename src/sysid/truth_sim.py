"""Phase A: hidden-truth data generator.

The truth simulator is deliberately *not* the identifier's model class (no inverse crime).
With ``TruthConfig.realistic()`` it adds, on top of hidden true parameters:

* **Backlash** – a hidden series hinge per arm joint between the motor side (which carries
  armature, damping, Coulomb friction and receives the servo torque) and the link, limited to
  ±half_play by a stiff joint-limit constraint. The servo loop is closed on the *output*
  angle (the STS3215's magnetic encoder sits on the output shaft), so play sits inside the loop.
  Design choice: hidden-joint backlash, not a command-hysteresis wrapper, because it also
  produces the load-dependent lost motion a real gearbox has.
* **Explicit servo law in Python**: tau = clip(kp*(u - q_meas) - kv*qdot, ±tau_max), torque on the
  motor joint. (The identifier uses MuJoCo's position actuator: same law, different numerics.)
* **Latency jitter** – each command is delivered after delay + U(-jitter, +jitter), order kept.
* **Different integrator / timestep** – RK4 at 0.25 ms vs the identifier's implicitfast at 0.5 ms.
* **Perturbed inertials** – every link mass and inertia scaled by U(1-ε, 1+ε), not fitted.
* **Firmware dead zone** – no corrective torque while |error| < 1.5 ticks (stops backlash hunting
  on unloaded joints, as the real firmware's dead-zone registers do).
* **Sensor model** – per-joint read skew, loop-timestamp jitter, Gaussian noise, 12-bit
  quantisation (4096 ticks/rev), dropped reads (NaN).

``TruthConfig.ideal()`` turns all of that off and uses the identifier's exact model class and
numerics; it is used by the recovery smoke test to check the fit stack in isolation.
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .data import Trajectory
from .model import INTEGRATORS, MJCF_PATH, MODEL_DIR, add_payload, build_model, joint_dofs, joint_qposadr
from .params import ARM_JOINTS, LOG_BOUNDS, ParamSet, nominal_params
from .rollout import SIM_DT, STATE_SPEC, step_controls

TICK = 2 * np.pi / 4096  # STS3215 12-bit magnetic encoder (verify against the datasheet)


@dataclass
class TruthConfig:
    params: ParamSet
    servo_mode: str = "explicit"          # "explicit" (python loop, output feedback) | "mujoco" (identifier class)
    dt: float = 0.00025
    integrator: str = "rk4"
    backlash_half_play: float = np.deg2rad(0.25)
    delay_jitter_s: float = 0.003
    quantize: bool = True
    noise_std: float = 0.5 * TICK
    dropout_prob: float = 0.003
    timestamp_jitter_s: float = 0.0003
    read_skew_s: float = 0.0002           # joint j is read j*skew after the cycle timestamp
    deadband_rad: float = 1.5 * TICK      # firmware position dead zone (no torque while |error| < deadband)
    mass_scale_eps: float = 0.10
    mass_scale: dict[str, float] = field(default_factory=dict)  # drawn from eps if empty
    period_s: float = 0.010               # bus cycle (100 Hz)

    @classmethod
    def ideal(cls, params: ParamSet) -> "TruthConfig":
        return cls(params=params, servo_mode="mujoco", dt=SIM_DT, integrator="implicitfast",
                   backlash_half_play=0.0, delay_jitter_s=0.0, quantize=False, noise_std=0.0,
                   dropout_prob=0.0, timestamp_jitter_s=0.0, read_skew_s=0.0, mass_scale_eps=0.0,
                   deadband_rad=0.0)

    @classmethod
    def realistic(cls, params: ParamSet, noise_mult: float = 1.0, unmodelled: bool = True) -> "TruthConfig":
        """Realistic sensor noise (scaled by noise_mult). ``unmodelled=False`` keeps the sensor model
        but removes the effects outside the identifier's model class."""
        c = cls(params=params, noise_std=0.5 * TICK * noise_mult, quantize=noise_mult > 0,
                dropout_prob=0.003 if noise_mult > 0 else 0.0)
        if not unmodelled:
            c.servo_mode, c.dt, c.integrator = "mujoco", SIM_DT, "implicitfast"
            c.backlash_half_play = 0.0
            c.delay_jitter_s = 0.0
            c.mass_scale_eps = 0.0
            c.timestamp_jitter_s = 0.0
            c.read_skew_s = 0.0
            c.deadband_rad = 0.0
        return c


BODY_OF_JOINT = {"shoulder_pan": "shoulder", "shoulder_lift": "upper_arm", "elbow_flex": "lower_arm",
                 "wrist_flex": "wrist", "wrist_roll": "gripper"}
LINK_BODIES = ["base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"]


def sample_truth(seed: int, nominal: ParamSet | None = None) -> ParamSet:
    """Draw hidden true parameters: log-uniform factors about nominal, offsets ±2°, delay 8–20 ms."""
    rng = np.random.default_rng(10_000 + seed)
    p = (nominal or nominal_params()).copy()
    ranges = {"kp": (0.6, 1.6), "damping": (0.6, 1.6), "frictionloss": (0.5, 2.0),
              "armature": (0.6, 1.6), "tau_max": (0.75, 1.25)}
    for k, (a, b) in ranges.items():
        assert a >= LOG_BOUNDS[k][0] and b <= LOG_BOUNDS[k][1]
        setattr(p, k, getattr(p, k) * np.exp(rng.uniform(np.log(a), np.log(b), size=5)))
    p.q0_offset = np.deg2rad(rng.uniform(-2.0, 2.0, size=5))
    p.delay_s = float(rng.uniform(0.008, 0.020))
    return p


def drift_params(p: ParamSet) -> ParamSet:
    """'Different day' truth: warmer gearbox, slightly sagging supply. Applied to the same arm."""
    q = p.copy()
    q.frictionloss = q.frictionloss * 0.85    # warm grease: lower Coulomb friction
    q.damping = q.damping * 0.92
    q.kp = q.kp * 0.95                         # lower supply voltage -> lower effective gain
    q.tau_max = q.tau_max * 0.95
    q.delay_s = q.delay_s + 0.001
    return q


# ---------------------------------------------------------------------------- truth model XML
def _truth_xml(half_play: float, mass_scale: dict[str, float]) -> str:
    tree = ET.parse(MJCF_PATH)
    root = tree.getroot()
    root.find("compiler").set("meshdir", str(MODEL_DIR / "assets"))
    parent_of = {c: p for p in root.iter() for c in p}
    for body in root.iter("body"):
        s = mass_scale.get(body.get("name"), 1.0)
        inert = body.find("inertial")
        if inert is not None and s != 1.0:
            inert.set("mass", repr(float(inert.get("mass")) * s))
            inert.set("fullinertia", " ".join(repr(float(v) * s) for v in inert.get("fullinertia").split()))
    for jname, bname in BODY_OF_JOINT.items():
        body = next(b for b in root.iter("body") if b.get("name") == bname)
        joint = next(j for j in body.findall("joint") if j.get("name") == jname)
        if half_play > 0:
            par = parent_of[body]
            idx = list(par).index(body)
            motor = ET.Element("body", {"name": f"{bname}_motor"})
            for a in ("pos", "quat"):
                if body.get(a) is not None:
                    motor.set(a, body.get(a))
                    del body.attrib[a]
            ET.SubElement(motor, "joint", {"name": f"{jname}_motor", "axis": joint.get("axis"), "type": "hinge",
                                           "range": joint.get("range"), "class": "sts3215"})
            ET.SubElement(motor, "inertial", {"pos": "0 0 0", "mass": "1e-4", "diaginertia": "1e-9 1e-9 1e-9"})
            par.remove(body)
            par.insert(idx, motor)
            motor.append(body)
            joint.set("range", f"{-half_play} {half_play}")
            joint.set("damping", "0.002")
            joint.set("frictionloss", "0")
            joint.set("armature", "0")
            joint.set("solreflimit", "0.002 1")
            joint.set("margin", "0")
    act = root.find("actuator")
    for pos in list(act):
        if pos.get("joint") in BODY_OF_JOINT:
            j = pos.get("joint")
            act.remove(pos)
            target = f"{j}_motor" if half_play > 0 else j
            ET.SubElement(act, "motor", {"name": j, "joint": target, "gear": "1", "ctrllimited": "false"})
    return ET.tostring(root, encoding="unicode")


class TruthSimulator:
    """Generates logged trajectories from commanded positions under a TruthConfig."""

    def __init__(self, cfg: TruthConfig, seed: int = 0, payload_kg: float = 0.0):
        self.cfg = cfg
        self.seed = seed
        self.payload_kg = payload_kg
        rng = np.random.default_rng(20_000 + seed)
        if cfg.mass_scale_eps > 0 and not cfg.mass_scale:
            cfg = copy.deepcopy(cfg)
            cfg.mass_scale = {b: float(rng.uniform(1 - cfg.mass_scale_eps, 1 + cfg.mass_scale_eps)) for b in LINK_BODIES}
            self.cfg = cfg
        p = cfg.params
        if cfg.servo_mode == "mujoco":
            self.m = build_model(p, timestep=cfg.dt, integrator=cfg.integrator, payload_kg=payload_kg,
                                 mass_scale=cfg.mass_scale or None)
            self.q_out_adr = joint_qposadr(self.m)
            self.v_out_adr = joint_dofs(self.m)
        else:
            spec = mujoco.MjSpec.from_string(_truth_xml(cfg.backlash_half_play, cfg.mass_scale))
            add_payload(spec, payload_kg)
            self.m = spec.compile()
            self.m.opt.timestep = cfg.dt
            self.m.opt.integrator = INTEGRATORS[cfg.integrator]
            self.m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
            mot = [f"{j}_motor" if cfg.backlash_half_play > 0 else j for j in ARM_JOINTS]
            mdof = np.array([self.m.jnt_dofadr[self.m.joint(j).id] for j in mot])
            self.m.dof_damping[mdof] = p.damping
            self.m.dof_frictionloss[mdof] = p.frictionloss
            self.m.dof_armature[mdof] = p.armature
            self.motor_qadr = np.array([self.m.jnt_qposadr[self.m.joint(j).id] for j in mot])
            self.motor_vadr = mdof
            self.q_out_adr = joint_qposadr(self.m)  # link-side joints (named as in the model)
            self.v_out_adr = joint_dofs(self.m)
        self.arm_act = np.array([self.m.actuator(j).id for j in ARM_JOINTS])
        self.grip_act = self.m.actuator("gripper").id
        self.grip_qadr = self.m.jnt_qposadr[self.m.joint("gripper").id]

    # ------------------------------------------------------------------------------------
    def _out_angle(self, d: mujoco.MjData) -> np.ndarray:
        q = d.qpos[self.q_out_adr].copy()
        if self.cfg.servo_mode == "explicit" and self.cfg.backlash_half_play > 0:
            q += d.qpos[self.motor_qadr]
        return q

    def run(self, u: np.ndarray, *, ug: np.ndarray | None = None, q_start: np.ndarray | None = None,
            name: str = "traj", family: str = "", session_id: str = "S0", amplitude_level: float = 1.0,
            rng_seed: int = 0, meta: dict | None = None) -> Trajectory:
        """Execute commanded arm positions ``u`` (n, 5), one per bus cycle; return the measured log."""
        cfg, p = self.cfg, self.cfg.params
        rng = np.random.default_rng([self.seed, rng_seed])
        n = len(u)
        ug = np.zeros(n) if ug is None else ug
        t = np.arange(n) * cfg.period_s
        if cfg.timestamp_jitter_s > 0:
            t = t + rng.normal(0, cfg.timestamp_jitter_s, n)
            t = np.maximum.accumulate(t + 1e-6 * np.arange(n))
            t -= t[0]
        q_true0 = (u[0] if q_start is None else q_start) - p.q0_offset  # start at rest at the first command
        m = self.m
        d = mujoco.MjData(m)
        d.qpos[self.q_out_adr] = q_true0 if cfg.servo_mode == "mujoco" or cfg.backlash_half_play == 0 else 0.0
        if cfg.servo_mode == "explicit" and cfg.backlash_half_play > 0:
            d.qpos[self.motor_qadr] = q_true0
        d.qpos[self.grip_qadr] = ug[0]
        mujoco.mj_forward(m, d)

        T_end = t[-1] + 0.05
        nsteps = int(np.ceil(T_end / cfg.dt)) + 1
        hist_t = cfg.dt * np.arange(nsteps + 1)
        hist_q = np.empty((nsteps + 1, 5))
        hist_v = np.empty((nsteps + 1, 5))
        hist_tau = np.zeros((nsteps + 1, 5))
        hist_q[0] = self._out_angle(d)
        hist_v[0] = 0

        if cfg.servo_mode == "mujoco":
            from mujoco import rollout as mj_rollout
            # physically exact delay: shift the grid so delayed command switches land on step edges
            phi = float(np.mod(p.delay_s, cfg.dt))
            hist_t = hist_t + phi
            c = step_controls(t, u, phi, nsteps, cfg.dt, p.delay_s) - p.q0_offset
            cg = step_controls(t, ug[:, None], phi, nsteps, cfg.dt, p.delay_s)
            ctrl = np.concatenate([c, cg], axis=1)[None]
            s0 = np.zeros(mujoco.mj_stateSize(m, STATE_SPEC))
            mujoco.mj_getState(m, d, s0, STATE_SPEC)
            st, _ = mj_rollout.rollout(m, mujoco.MjData(m), s0[None], ctrl)
            hist_q[1:] = st[0][:, 1 + self.q_out_adr]
            hist_v[1:] = st[0][:, 1 + m.nq + self.v_out_adr]
        else:
            # command delivery times with jitter (order preserved)
            deliver = t + p.delay_s + (rng.uniform(-cfg.delay_jitter_s, cfg.delay_jitter_s, n)
                                       if cfg.delay_jitter_s > 0 else 0.0)
            deliver = np.maximum.accumulate(deliver)
            step_of_cmd = np.ceil(deliver / cfg.dt - 1e-9).astype(int)
            kp, kv, tmax, off = p.kp, p.kv, p.tau_max, p.q0_offset
            target = u[0] - off
            gtarget = ug[0]
            ci = 0
            bl = cfg.backlash_half_play > 0
            db = cfg.deadband_rad
            qa, va, ma, mv = self.q_out_adr, self.v_out_adr, (self.motor_qadr if bl else None), (self.motor_vadr if bl else None)
            ctrl = d.ctrl
            qpos, qvel = d.qpos, d.qvel
            arm_act, grip_act = self.arm_act, self.grip_act
            for s in range(nsteps):
                while ci < n and step_of_cmd[ci] <= s:
                    target = u[ci] - off
                    gtarget = ug[ci]
                    ci += 1
                if bl:
                    qo = qpos[qa] + qpos[ma]
                    vo = qvel[va] + qvel[mv]
                else:
                    qo = qpos[qa]
                    vo = qvel[va]
                err = target - qo
                if db > 0:
                    err = np.where(np.abs(err) < db, 0.0, err)
                tau = kp * err - kv * vo
                np.clip(tau, -tmax, tmax, out=tau)
                ctrl[arm_act] = tau
                ctrl[grip_act] = gtarget
                mujoco.mj_step(m, d)
                hist_q[s + 1] = qpos[qa] + qpos[ma] if bl else qpos[qa]
                hist_v[s + 1] = qvel[va] + qvel[mv] if bl else qvel[va]
                hist_tau[s + 1] = tau

        # ---- sensor model
        q_meas = np.empty((n, 5))
        v_meas = np.empty((n, 5))
        for j in range(5):
            tj = t + j * cfg.read_skew_s
            q_meas[:, j] = np.interp(tj, hist_t, hist_q[:, j])
            v_meas[:, j] = np.interp(tj, hist_t, hist_v[:, j])
        q_meas += p.q0_offset
        if cfg.noise_std > 0:
            q_meas += rng.normal(0, cfg.noise_std, q_meas.shape)
        if cfg.quantize:
            q_meas = np.round(q_meas / TICK) * TICK
            v_meas = np.round(v_meas / (50 * TICK)) * (50 * TICK)  # coarse speed register
        if cfg.dropout_prob > 0:
            drop = rng.random(n) < cfg.dropout_prob
            q_meas[drop] = np.nan
        tau_s = np.vstack([np.interp(t, hist_t, hist_tau[:, j]) for j in range(5)]).T
        load = np.round(1000 * tau_s / p.tau_max)             # STS-style load register, ‰ of max
        temp = 32.0 + np.cumsum(np.abs(tau_s).sum(1)) * cfg.period_s * 0.02
        volt = 12.0 - 0.05 * np.abs(tau_s).sum(1) + rng.normal(0, 0.02, n)
        return Trajectory(name, family, t, u, q_meas, ug, ug.copy(), session_id, amplitude_level, self.payload_kg,
                          extras={"velocity": v_meas, "load": load, "temperature": temp, "voltage": volt},
                          meta=dict(meta or {}))


# ------------------------------------------------------------------------- parallel generation
def _gen_one(args):
    cfg, seed, payload, spec = args
    sim = TruthSimulator(cfg, seed=seed, payload_kg=payload)
    return sim.run(spec["u"], ug=spec.get("ug"), name=spec["name"], family=spec["family"],
                   session_id=spec.get("session_id", "S0"), amplitude_level=spec.get("amplitude_level", 1.0),
                   rng_seed=spec.get("rng_seed", 0),
                   meta={k: spec[k] for k in ("joint", "seed", "speed") if k in spec})


def generate(cfg: TruthConfig, specs: list[dict], seed: int = 0, payload_kg: float = 0.0,
             workers: int | None = None) -> list[Trajectory]:
    """Run many commanded trajectories through the truth sim in parallel processes."""
    if cfg.mass_scale_eps > 0 and not cfg.mass_scale:  # draw once so all trajectories share one arm
        cfg = TruthSimulator(cfg, seed=seed, payload_kg=0.0).cfg
    jobs = [(cfg, seed, payload_kg, s) for s in specs]
    if workers == 1 or len(jobs) == 1 or cfg.servo_mode == "mujoco":
        return [_gen_one(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_gen_one, jobs))
