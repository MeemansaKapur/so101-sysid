import numpy as np

from sysid.hardware.bus import FakeBus
from sysid.hardware.logger import Watchdog, run_spec
from sysid.trajectories import generators as G
from sysid.truth_sim import TruthConfig, sample_truth


def test_fake_bus_logs_a_trajectory():
    spec = G.chirp(1)
    bus = FakeBus(TruthConfig.realistic(sample_truth(0)), q_start=spec["u"][0])
    bus.connect()
    res = run_spec(bus, spec, "S9")
    assert res.aborted is None
    assert abs(res.loop_hz_measured - 100.0) < 1.0
    err = np.nanmax(np.abs(res.traj.q - res.traj.u))
    assert np.rad2deg(err) < 5.0


def test_watchdog_trips_and_unsafe_spec_refused():
    spec = G.large_steps(0)
    bus = FakeBus(TruthConfig.realistic(sample_truth(0)), q_start=spec["u"][0])
    bus.connect()
    res = run_spec(bus, spec, "S9", watchdog=Watchdog(err_limit_rad=np.deg2rad(2.0), hold_s=0.05))
    assert res.aborted and "tracking error" in res.aborted
    bad = {**spec, "u": spec["u"] + np.deg2rad(200.0)}
    assert "refused" in run_spec(bus, bad, "S9").aborted
