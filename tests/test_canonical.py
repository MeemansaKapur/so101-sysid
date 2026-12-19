import numpy as np

from sysid import io_canonical as io
from sysid.trajectories import generators as G
from sysid.truth_sim import TruthConfig, TruthSimulator, sample_truth


def _traj():
    p = sample_truth(0)
    return TruthSimulator(TruthConfig.realistic(p), seed=0).run(G.chirp(3)["u"], name="chirp_w", family="chirp")


def test_roundtrip(tmp_path):
    tr = _traj()
    f = io.write(tr, tmp_path)
    back = io.read(f)
    assert back.name == tr.name and back.family == "chirp"
    np.testing.assert_array_equal(back.u, tr.u)
    np.testing.assert_array_equal(np.isnan(back.q), np.isnan(tr.q))
    np.testing.assert_allclose(back.q[np.isfinite(back.q)], tr.q[np.isfinite(tr.q)])


def test_validators_pass_clean_and_catch_bad_time():
    tr = _traj()
    rep = io.validate(tr)
    assert rep.passed, rep.checks
    assert 0.0 <= rep.lookahead_s < 0.05
    tr.t[50] = tr.t[48]
    assert not io.validate(tr).checks["V-TIME-01 monotonic"]
