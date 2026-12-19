import numpy as np

from sysid import safety
from sysid.trajectories import generators as G


def test_limit_violation_rejected():
    spec = G.large_steps(0)
    spec = {**spec, "u": spec["u"].copy()}
    spec["u"][100:150, 0] = np.deg2rad(108)  # inside the hard limit (110) but outside the 5 deg inset
    r = safety.check(spec)
    assert not r.ok and any("inset limits" in s for s in r.reasons)


def test_table_collision_rejected():
    u = G.min_jerk(G.CENTER, np.deg2rad([0, 0, 90, 0, 0]), 2.0)
    r = safety.check({"name": "down", "family": "holds", "u": u})
    assert not r.ok and any("collision" in s for s in r.reasons)


def test_fast_command_rejected():
    u = G.min_jerk(G.CENTER, G.CENTER + np.deg2rad([60, 0, 0, 0, 0]), 0.2)
    r = safety.check({"name": "fast", "family": "fourier", "u": u})
    assert not r.ok and any("velocity" in s for s in r.reasons)


def test_designed_chirp_passes():
    assert safety.check(G.chirp(2)).ok
