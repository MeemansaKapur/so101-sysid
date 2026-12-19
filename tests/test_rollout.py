import numpy as np

from sysid.data import Trajectory
from sysid.params import nominal_params
from sysid.rollout import WindowedProblem, free_replay, step_controls, zoh_integral
from sysid.trajectories import generators as G
from sysid.truth_sim import TruthConfig, TruthSimulator, sample_truth


def test_zoh_integral_matches_numeric():
    t = np.array([0.0, 0.01, 0.02, 0.035])
    u = np.array([[1.0], [3.0], [-2.0], [5.0]])
    tq = np.linspace(-0.01, 0.05, 61)
    fine = np.linspace(-0.01, 0.05, 60001)
    k = np.clip(np.searchsorted(t, fine, side="right") - 1, 0, None)
    num = np.concatenate([[0], np.cumsum(u[k, 0][:-1] * np.diff(fine))])
    num -= np.interp(0.0, fine, num)
    np.testing.assert_allclose(zoh_integral(t, u, tq)[:, 0], np.interp(tq, fine, num), atol=2e-5)


def test_step_controls_exact_zoh_when_aligned():
    t = np.arange(10) * 0.01
    u = np.arange(10, dtype=float)[:, None]
    c = step_controls(t, u, 0.0, 40, 0.0025, 0.005)  # 5 ms delay = 2 steps
    assert np.allclose(c[:2, 0], 0.0) and np.allclose(c[2:6, 0], 0.0) and np.allclose(c[6:10, 0], 1.0)


def test_huge_kp_zero_delay_tracks_commands():
    p = nominal_params()
    p.kp[:] = 2e4; p.kv[:] = 60.0; p.tau_max[:] = 200.0; p.delay_s = 0.0
    spec = G.fourier(1, scale=0.3)
    t = np.arange(len(spec["u"])) * G.PERIOD
    tr = Trajectory("x", "fourier", t, spec["u"], spec["u"].copy())
    pred = free_replay(tr, p)
    assert np.rad2deg(np.abs(pred - spec["u"]).max()) < 0.5


def test_ideal_truth_is_reproduced_exactly_by_the_identifier_model():
    """Identifier rollout at the true params must reproduce ideal-truth data (no noise, same class)."""
    p = sample_truth(3)
    spec = G.large_steps(2)
    tr = TruthSimulator(TruthConfig.ideal(p)).run(spec["u"])
    # open-loop replay: exact once the estimated initial velocity (5-pt Savitzky-Golay, which picks up the
    # first-sample gravity sag) has washed out
    e = np.rad2deg(np.abs(free_replay(tr, p) - tr.q))
    assert e[:50].max() < 0.01 and e[50:].max() < 1e-6, (e[:50].max(), e[50:].max())
    # windowed replay resets each window from a Savitzky-Golay velocity estimate, so mid-transient
    # windows carry a small initial-state error; it must stay far below the noise floor in RMS
    prob = WindowedProblem([tr])
    rms = np.rad2deg(np.sqrt(np.mean((prob.predict(p) - prob.y) ** 2)))
    assert rms < 0.005, rms


def test_rollout_is_deterministic():
    p = sample_truth(1)
    tr = TruthSimulator(TruthConfig.ideal(p)).run(G.chirp(1)["u"])
    prob = WindowedProblem([tr])
    a, b = prob.predict(p), prob.predict_many([p, p])[1]
    assert np.array_equal(a, b)
