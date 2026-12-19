"""CI recovery smoke test: tiny Phase A problem (1 joint, 3 params, no unmodelled effects, ~10 s of
data) must recover the parameters within 2 %. Exercises truth sim -> windows -> objective -> FD
Jacobian -> trust-region fit."""
import time

import numpy as np

from sysid.fit import FitConfig, run_ls
from sysid.objective import Objective, estimate_noise_sigma
from sysid.params import ParamSpace, nominal_params
from sysid.rollout import WindowedProblem
from sysid.trajectories import generators as G
from sysid.truth_sim import TruthConfig, TruthSimulator, sample_truth


def _fit(seed=0):
    truth = sample_truth(seed)
    spec = G.large_steps(3)
    tr = TruthSimulator(TruthConfig.ideal(truth)).run(spec["u"][:1000], name="ls", family="large_steps")
    names = ["damping[wrist_flex]", "armature[wrist_flex]", "tau_max[wrist_flex]"]
    space = ParamSpace(names, nominal_params(), fixed=truth)
    jw = np.zeros(5); jw[3] = 1.0
    obj = Objective(WindowedProblem([tr]), space, estimate_noise_sigma([tr]), lam=0.0, joint_weights=jw)
    res = run_ls(obj, space.to_x(nominal_params()), 40, FitConfig(), "smoke")
    return space.from_x(res.x), truth, names


def test_recovery_smoke():
    t0 = time.time()
    est, truth, names = _fit(0)
    for n in names:
        assert abs(est.get(n) / truth.get(n) - 1) < 0.02, (n, est.get(n), truth.get(n))
    assert time.time() - t0 < 120


def test_same_seed_same_parameters():
    a, _, names = _fit(0)
    b, _, _ = _fit(0)
    assert all(a.get(n) == b.get(n) for n in names)
