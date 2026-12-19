import numpy as np

from sysid.calibration import calibrate, simulate_observations
from sysid.truth_sim import sample_truth


def test_base_tag_recovers_offsets():
    p = sample_truth(2)
    r = calibrate(simulate_observations(p, n=20, seed=2, mode="base_tag"))
    err = np.rad2deg(np.abs(r.offset - p.q0_offset))
    assert err.max() < 0.6, err
    assert np.isfinite(r.se).all()


def test_camera_only_pan_offset_is_unobservable():
    p = sample_truth(2)
    r = calibrate(simulate_observations(p, n=20, seed=2, mode="camera_only"))
    assert not np.isfinite(r.se[0])          # shoulder_pan absorbed by the unknown camera yaw
    assert np.isfinite(r.se[1:]).all()
