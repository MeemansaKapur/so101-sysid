import numpy as np

from sysid.data import Trajectory
from sysid.fit import xcorr_delay
from sysid.objective import estimate_noise_sigma
from sysid.trajectories import generators as G
from sysid.truth_sim import TICK


def test_xcorr_recovers_injected_delay_within_one_sample():
    spec = G.chirp(1)
    t = np.arange(len(spec["u"])) * G.PERIOD
    for d in (0.010, 0.023, 0.037):
        q = np.stack([np.interp(t - d, t, spec["u"][:, j]) for j in range(5)], 1)
        tr = Trajectory("c", "chirp", t, spec["u"], q, meta={"joint": 1})
        assert abs(xcorr_delay([tr]) - d) < G.PERIOD


def test_noise_sigma_floor_is_quantisation():
    u = np.tile(G.CENTER, (400, 1))
    t = np.arange(400) * 0.01
    tr = Trajectory("h", "holds", t, u, u.copy())
    np.testing.assert_allclose(estimate_noise_sigma([tr]), TICK / np.sqrt(12))
