"""Identifiability and uncertainty at the optimum.

1. Sensitivity Jacobian S = dr/dx of the whitened data residuals (x = log-normalised params).
2. SVD of S: small singular values = directions the data cannot determine; the right singular
   vectors say which parameter combinations are confounded.
3. Covariance  Sigma = s^2 (S^T S)^-1, s^2 = RSS / (N - p)  ->  95 % CIs and correlation matrix.
   Residuals of a windowed output-error fit are correlated within a window (and oscillatory: the
   servo rings at ~26 Hz), so the naive formula is overconfident. We also report the
   **window-clustered sandwich** covariance
       Sigma_cl = (S^T S)^-1 (sum_w S_w^T r_w r_w^T S_w) (S^T S)^-1,
   valid under arbitrary within-window correlation/heteroscedasticity, assuming windows are
   independent. (An integrated-autocorrelation-time inflation was tried first and rejected: on
   oscillatory residuals the ACF sum cancels and it returned tau = 1, i.e. no correction.)
4. Pruning: a parameter with relative 95 % CI > 100 % or |corr| > 0.95 with a better-determined
   partner is fixed to nominal and the fit repeated.
5. Bootstrap: moving-block (window) resampling within each trajectory, refit, percentile CIs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .params import LINEAR_SCALE, ParamSpace, ParamSet, split_name

Z95 = 1.959963984540054


@dataclass
class Identifiability:
    names: list[str]
    x: np.ndarray
    se_x: np.ndarray                 # naive standard errors in x-space
    se_x_eff: np.ndarray             # window-clustered sandwich (robust) standard errors
    corr: np.ndarray
    singular_values: np.ndarray
    Vt: np.ndarray
    cond: float
    sigma2_hat: float
    tau_int: float
    n_data: int
    rel_ci95: np.ndarray = field(default=None)       # relative half-width (log params) / abs for linear
    ci95: dict = field(default_factory=dict)          # physical-units CI (naive)
    ci95_eff: dict = field(default_factory=dict)      # physical-units CI (sandwich)

    def summary_rows(self, space: ParamSpace, truth: ParamSet | None = None) -> list[dict]:
        p = space.from_x(self.x)
        rows = []
        for i, n in enumerate(self.names):
            row = {"param": n, "value": p.get(n), "nominal": space.nominal.get(n),
                   "ci95_lo": self.ci95[n][0], "ci95_hi": self.ci95[n][1],
                   "ci95eff_lo": self.ci95_eff[n][0], "ci95eff_hi": self.ci95_eff[n][1],
                   "rel_ci95": float(self.rel_ci95[i])}
            if truth is not None:
                row["truth"] = truth.get(n)
            rows.append(row)
        return rows


def integrated_autocorr_time(r: np.ndarray, segments: list[slice], max_lag: int = 50) -> float:
    """tau_int = 1 + 2 sum_k rho_k, averaged over windows and joints (Sokal-style truncation)."""
    acs = []
    for sl in segments:
        seg = r[sl]
        if seg.shape[0] < max_lag + 5:
            continue
        for j in range(seg.shape[1]):
            x = seg[:, j] - seg[:, j].mean()
            v = x @ x
            if v <= 0:
                continue
            acs.append([1.0] + [float(x[:-k] @ x[k:] / v) for k in range(1, max_lag)])
    if not acs:
        return 1.0
    rho = np.mean(acs, axis=0)
    tau = 1.0
    for k in range(1, len(rho)):
        tau += 2 * rho[k]
        if k >= 5 * tau:  # automatic window
            break
    return float(max(tau, 1.0))


def analyze(S: np.ndarray, r_data: np.ndarray, x: np.ndarray, space: ParamSpace,
            segments: list[slice] | None = None, nres_cols: int = 5) -> Identifiability:
    N, p = S.shape
    rss = float(r_data @ r_data)
    s2 = rss / max(N - p, 1)
    U, sv, Vt = np.linalg.svd(S, full_matrices=False)
    tiny = sv.max() * 1e-12
    inv = (Vt.T / np.maximum(sv, tiny) ** 2) @ Vt
    cov = s2 * inv
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    d = np.where(se > 0, se, 1.0)
    corr = cov / np.outer(d, d)
    tau = integrated_autocorr_time(r_data.reshape(-1, nres_cols), segments) if segments else 1.0
    if segments:
        Sinv = (Vt.T / np.maximum(sv, tiny) ** 2) @ Vt          # (S^T S)^-1
        meat = np.zeros((p, p))
        for sl in segments:
            rows = slice(sl.start * nres_cols, sl.stop * nres_cols)
            g = S[rows].T @ r_data[rows]
            meat += np.outer(g, g)
        G = len(segments)
        cov_cl = (G / max(G - 1, 1)) * Sinv @ meat @ Sinv     # small-sample cluster correction
        se_eff = np.sqrt(np.maximum(np.diag(cov_cl), 0))
    else:
        se_eff = se.copy()
    ident = Identifiability(list(space.names), x.copy(), se, se_eff, corr, sv, Vt,
                            float(sv.max() / max(sv.min(), tiny)), s2, tau, N)
    ident.rel_ci95 = np.empty(p)
    for i, n in enumerate(space.names):
        ident.ci95[n] = _ci(space, x, i, se[i])
        ident.ci95_eff[n] = _ci(space, x, i, se_eff[i])
        ident.rel_ci95[i] = (np.exp(Z95 * se[i]) - 1) if space.is_log(i) else Z95 * se[i] * LINEAR_SCALE[space.kinds[i]]
    return ident


def _ci(space: ParamSpace, x: np.ndarray, i: int, se: float) -> tuple[float, float]:
    lo, hi = x.copy(), x.copy()
    lo[i] -= Z95 * se
    hi[i] += Z95 * se
    n = space.names[i]
    return space.from_x(lo).get(n), space.from_x(hi).get(n)


def prune(ident: Identifiability, space: ParamSpace, rel_ci_max: float = 1.0, corr_max: float = 0.95,
          delay_ci_max: float = 0.005, use_eff: bool = True) -> tuple[list[str], list[tuple[str, str]]]:
    """Return (names to fix, reasons). Uses the autocorrelation-corrected errors by default."""
    se = ident.se_x_eff if use_eff else ident.se_x
    drop: dict[str, str] = {}
    for i, n in enumerate(space.names):
        kind = space.kinds[i]
        if space.is_log(i):
            if np.exp(Z95 * se[i]) - 1 > rel_ci_max:
                drop[n] = f"rel. 95% CI {100 * (np.exp(Z95 * se[i]) - 1):.0f}% > {100 * rel_ci_max:.0f}%"
        elif kind == "delay_s" and Z95 * se[i] * LINEAR_SCALE[kind] > delay_ci_max:
            drop[n] = f"delay CI ±{1e3 * Z95 * se[i] * LINEAR_SCALE[kind]:.1f} ms"
    p = len(space.names)
    for a in range(p):
        for b in range(a + 1, p):
            na, nb = space.names[a], space.names[b]
            if na in drop or nb in drop:
                continue
            if abs(ident.corr[a, b]) > corr_max:
                worse = na if se[a] > se[b] else nb
                drop[worse] = f"|corr| with {nb if worse == na else na} = {abs(ident.corr[a, b]):.3f}"
    return list(drop), list(drop.items())


def confounded_directions(ident: Identifiability, k: int = 3, top: int = 4) -> list[dict]:
    """The k weakest directions: singular value and the parameters with the largest loadings."""
    out = []
    for i in range(1, k + 1):
        v = ident.Vt[-i]
        idx = np.argsort(-np.abs(v))[:top]
        out.append({"sv": float(ident.singular_values[-i]),
                    "loadings": [(ident.names[j], float(v[j])) for j in idx]})
    return out


def kind_of(name: str) -> str:
    return split_name(name)[0]
