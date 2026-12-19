"""Isaac Sim parity, headless (Phase C on a GPU machine).

STATUS: written, NOT executed in this repository's runs: Isaac Sim needs an NVIDIA RTX GPU and
this project was built on an Apple-silicon laptop. The same layers L1-L5 were run against
pinocchio and MuJoCo's URDF importer instead (``layers.py``, reports/parity/). Run this with
Isaac Sim's own Python (``./python.sh``), e.g. on a short cloud RTX rental:

    ./python.sh so101-sysid/src/sysid/parity/isaac_parity.py --urdf reports/parity/so101_identified.urdf \
        --params models/so101/params/so101_identified_phaseA_<date>.yaml --out reports/parity/isaac.json

**Verify** module paths against the installed Isaac Sim version; the extension/module names below
follow Isaac Sim 4.x conventions (``isaacsim.*``) and have changed across releases.
"""

from __future__ import annotations

import argparse
import json


def main() -> None:  # pragma: no cover - requires Isaac Sim
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_fk", type=int, default=1000)
    a = ap.parse_args()

    from isaacsim import SimulationApp  # noqa: F401  (must be created before other omni imports)
    app = SimulationApp({"headless": True})
    import numpy as np
    import yaml
    import omni.kit.commands
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation

    params = yaml.safe_load(open(a.params))["params"]
    # 1. import URDF -> USD with fixed base, no mesh merging, joint drives as position drives
    _, cfg = omni.kit.commands.execute("URDFCreateImportConfig")
    cfg.fix_base = True
    cfg.merge_fixed_joints = False
    cfg.make_default_prim = True
    cfg.default_drive_type = 1  # position
    _, prim_path = omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=a.urdf, import_config=cfg)
    world = World(physics_dt=1 / 2000.0, rendering_dt=1 / 60.0)
    art = Articulation(prim_path)
    world.reset()
    names = art.dof_names
    report = {"dof_names": list(names)}

    # L1: FK of every link at random configurations vs MuJoCo (exported reference file)
    ref = np.load(a.urdf.replace(".urdf", "_fk_reference.npz"))
    errs = []
    for q, pos in zip(ref["q"][: a.n_fk], ref["link_pos"][: a.n_fk]):
        art.set_joint_positions(q[None])
        world.step(render=False)
        lp, _ = art.get_link_poses() if hasattr(art, "get_link_poses") else (None, None)
        if lp is not None:
            errs.append(float(np.abs(np.asarray(lp)[0][: pos.shape[0]] - pos).max()))
    report["L1_max_pos_err_m"] = max(errs) if errs else None

    # L3: joint properties as configured after import (expect armature missing -> set it)
    report["L3_after_import"] = {"stiffness": art.get_gains()[0].tolist() if hasattr(art, "get_gains") else None}
    # naive mapping (see mapping.py): stiffness=kp, damping=kv+damping, maxForce=tau_max, armature
    kp = np.array([params["kp"][n] for n in names if n in params["kp"]])
    kd = np.array([params["kv"][n] + params["damping"][n] for n in names if n in params["kp"]])
    if hasattr(art, "set_gains"):
        art.set_gains(kps=kp[None], kds=kd[None])
    # L4/L5: replay held-out commands (exported by scripts/parity_report.py) and log joint traces
    cmds = np.load(a.urdf.replace(".urdf", "_replay_commands.npz"))
    traces = []
    for k in range(len(cmds["u"])):
        art.set_joint_position_targets(cmds["u"][k][None])
        for _ in range(int(cmds["period"] * 2000)):
            world.step(render=False)
        traces.append(np.asarray(art.get_joint_positions())[0].tolist())
    report["L5_trace"] = traces
    json.dump(report, open(a.out, "w"))
    app.close()


if __name__ == "__main__":
    main()
