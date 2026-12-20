"""Static report figures (PNG). One light theme, palette slots from the validated reference
palette in fixed order; identity is never colour-alone (legends + line styles + labels)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .params import ARM_JOINTS  # noqa: E402

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
S1, S2, S3, S4, S5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
MODEL_STYLE = {
    "measured": dict(color=INK, lw=1.4, ls="-"),
    "nominal": dict(color=S2, lw=1.6, ls="--"),
    "nominal+calib": dict(color=S4, lw=1.6, ls="-."),
    "identified": dict(color=S1, lw=2.0, ls="-"),
    "oracle": dict(color=S3, lw=1.6, ls=":"),
}
SHORT = {"shoulder_pan": "pan", "shoulder_lift": "lift", "elbow_flex": "elbow", "wrist_flex": "w.flex",
         "wrist_roll": "w.roll"}


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
        "axes.titlecolor": INK, "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
    })


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def param_recovery(rows: list[dict], path: str, title: str = "Parameter recovery (Phase A)") -> None:
    """rows: dicts with param, value, truth, nominal, ci95eff_lo/hi, fixed(bool). Plots est/true ratio."""
    _style()
    kinds = ["kp", "damping", "frictionloss", "armature", "tau_max"]
    fig, axes = plt.subplots(1, len(kinds), figsize=(13, 3.2), sharey=True)
    for ax, k in zip(axes, kinds):
        rs = [r for r in rows if r["param"].startswith(k + "[")]
        x = np.arange(len(rs))
        for i, r in enumerate(rs):
            ratio = r["value"] / r["truth"]
            fixed = r.get("fixed", False)
            if not fixed and np.isfinite(r.get("ci95eff_lo", np.nan)):
                lo, hi = r["ci95eff_lo"] / r["truth"], r["ci95eff_hi"] / r["truth"]
                ax.plot([i, i], [max(lo, 0.05), min(hi, 20)], color=S1, lw=2, solid_capstyle="round", alpha=0.45)
            ax.plot(i, ratio, "o", ms=7, color=INK2 if fixed else S1, mfc=SURF if fixed else S1, mew=1.5)
            ax.plot(i, r["nominal"] / r["truth"], "x", ms=6, color=S2, mew=1.5)
        ax.axhline(1, color=INK, lw=1)
        ax.axhspan(0.9, 1.1, color=GRID, alpha=0.6, lw=0)
        ax.set_xticks(x, [SHORT[ARM_JOINTS[i]] for i in range(len(rs))], rotation=0)
        ax.set_title(k)
        ax.set_yscale("log")
        ax.set_ylim(0.25, 4)
    axes[0].set_ylabel("estimate / truth (log)")
    axes[0].set_yticks([0.25, 0.5, 0.9, 1, 1.1, 2, 4], ["0.25", "0.5", "0.9", "1", "1.1", "2", "4"])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color=S1, ls="", ms=7, label="identified (bar: 95% CI, window-clustered sandwich)"),
         Line2D([], [], marker="o", color=INK2, mfc=SURF, ls="", ms=7, label="pruned, fixed to nominal"),
         Line2D([], [], marker="x", color=S2, ls="", ms=6, label="nominal (start)")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(title + "   (grey band: ±10 %)", color=INK)
    _save(fig, path)


def singular_values(sv: np.ndarray, path: str, weakest: list[dict] | None = None,
                    title="Sensitivity Jacobian singular values") -> None:
    _style()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.semilogy(np.arange(1, len(sv) + 1), sv / sv.max(), "o-", color=S1, lw=2, ms=5)
    ax.set_xlabel("index")
    ax.set_ylabel("σ_i / σ_max")
    ax.set_title(title + f"  (cond = {sv.max() / sv.min():.2e})")
    if weakest:
        txt = "\n".join(f"σ={w['sv']:.2g}: " + ", ".join(f"{n} {v:+.2f}" for n, v in w["loadings"][:3])
                        for w in weakest[:3])
        ax.text(0.02, 0.04, "weakest directions:\n" + txt, transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
    _save(fig, path)


def corr_heatmap(corr: np.ndarray, names: list[str], path: str, title="Parameter correlation") -> None:
    _style()
    n = len(names)
    fig, ax = plt.subplots(figsize=(0.32 * n + 2.5, 0.32 * n + 1.5))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#c0392b", "#f0b8a8", "#f2f2f2", "#a9c8ef", "#1f5fae"])
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap=cmap)
    ax.set_xticks(range(n), names, rotation=90, fontsize=6)
    ax.set_yticks(range(n), names, fontsize=6)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="correlation")
    ax.set_title(title)
    _save(fig, path)


def heldout_traces(t, meas, preds: dict[str, np.ndarray], path: str, title: str) -> None:
    _style()
    fig, axes = plt.subplots(5, 2, figsize=(12, 9), sharex=True, gridspec_kw={"width_ratios": [1.3, 1]})
    for j in range(5):
        ax, ae = axes[j]
        ax.plot(t, np.rad2deg(meas[:, j]), label="measured", **MODEL_STYLE["measured"])
        for name, pr in preds.items():
            ax.plot(t, np.rad2deg(pr[:, j]), label=name, **MODEL_STYLE.get(name, {}))
            ae.plot(t, np.rad2deg(pr[:, j] - meas[:, j]), label=name, **MODEL_STYLE.get(name, {}))
        ax.set_ylabel(f"{SHORT[ARM_JOINTS[j]]} [deg]")
        ae.set_ylabel("sim − meas [deg]")
        ae.axhline(0, color=INK, lw=0.8)
    axes[0, 0].legend(ncol=4, loc="upper left", fontsize=8)
    axes[-1, 0].set_xlabel("time [s]")
    axes[-1, 1].set_xlabel("time [s]")
    fig.suptitle(title, color=INK)
    _save(fig, path)


def model_bars(summary, path: str, metric: str, ylabel: str, title: str) -> None:
    """summary: DataFrame indexed by (set, model) with column ``metric``."""
    _style()
    sets = list(dict.fromkeys(summary.index.get_level_values(0)))
    models = [m for m in ["nominal", "nominal+calib", "identified", "oracle"] if m in summary.index.get_level_values(1)]
    fig, ax = plt.subplots(figsize=(1.9 * len(sets) + 2, 3.4))
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        vals = [summary.loc[(s, m), metric] if (s, m) in summary.index else np.nan for s in sets]
        xs = np.arange(len(sets)) + (k - (len(models) - 1) / 2) * w
        ax.bar(xs, vals, width=w - 0.02, color=MODEL_STYLE[m]["color"], label=m)
        for x, v in zip(xs, vals):
            if np.isfinite(v):
                ax.text(x, v, f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(range(len(sets)), sets)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, np.nanmax(summary[metric].values) * 1.15)
    ax.legend(ncol=len(models), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _save(fig, path)


def bode_plot(b: dict[str, dict], path: str, title: str) -> None:
    """b: {model_name: bode-dict from evaluate.bode} ; uses 'meas' from the first entry."""
    _style()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 5), sharex=True)
    first = next(iter(b.values()))["meas"]
    sel = (first["f"] > 0.15) & (first["f"] < 8) & (first["coh"] > 0.5)
    a1.semilogx(first["f"][sel], first["mag_db"][sel], label="measured", **MODEL_STYLE["measured"])
    a2.semilogx(first["f"][sel], first["phase_deg"][sel], **MODEL_STYLE["measured"])
    for name, d in b.items():
        s = d["sim"]
        a1.semilogx(s["f"][sel], s["mag_db"][sel], label=name, **MODEL_STYLE.get(name, {}))
        a2.semilogx(s["f"][sel], s["phase_deg"][sel], **MODEL_STYLE.get(name, {}))
    a1.set_ylabel("|H| [dB]")
    a2.set_ylabel("phase [deg]")
    a2.set_xlabel("frequency [Hz] (coherence > 0.5 only)")
    a1.legend(fontsize=8)
    a1.set_title(title)
    _save(fig, path)


def line_plot(x, ys: dict[str, np.ndarray], path: str, xlabel: str, ylabel: str, title: str, logx=False,
              logy=False, hline: float | None = None, hline_label: str = "") -> None:
    _style()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    cols = [S1, S2, S3, S4, S5, "#008a17", "#6a4ce2", "#ec4647"]
    for (name, y), c in zip(ys.items(), cols):
        ax.plot(x, y, "o-", color=c, lw=2, ms=5, label=name)
    if hline is not None:
        ax.axhline(hline, color=INK2, lw=1, ls="--", label=hline_label)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if len(ys) > 1 or hline is not None:
        ax.legend(fontsize=8)
    _save(fig, path)
