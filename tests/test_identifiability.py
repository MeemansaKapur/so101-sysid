import numpy as np

from sysid.identifiability import analyze
from sysid.params import ParamSpace, nominal_params


def test_sandwich_covers_under_within_window_correlation():
    """Linear model whose regressors and errors are both correlated within windows: the naive Jacobian
    CI under-covers, the window-clustered sandwich CI is close to nominal 95 %."""
    rng = np.random.default_rng(0)
    sp = ParamSpace(["damping[shoulder_pan]", "armature[shoulder_pan]"], nominal_params())
    G, L, R = 40, 60, 300
    cov_naive = cov_sand = 0
    for _ in range(R):
        Sc = rng.normal(size=(G, 1, 5, 2))
        S = (Sc + 0.3 * rng.normal(size=(G, L, 5, 2))).reshape(-1, 2)
        e = (rng.normal(size=(G, 1, 5)) + 0.3 * rng.normal(size=(G, L, 5))).reshape(-1)
        b = np.linalg.lstsq(S, e, rcond=None)[0]
        idf = analyze(S, e - S @ b, b, sp, [slice(g * L, (g + 1) * L) for g in range(G)])
        cov_naive += abs(b[0]) < 1.96 * idf.se_x[0]
        cov_sand += abs(b[0]) < 1.96 * idf.se_x_eff[0]
    assert cov_naive / R < 0.6
    assert 0.88 < cov_sand / R < 0.99
