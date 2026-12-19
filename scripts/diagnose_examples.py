"""Residual diagnostics for held-out trajectories: nominal vs identified (reports/diagnose/)."""
from sysid import io_canonical as io
from sysid.diagnose import diagnose
from sysid.model import REPO_ROOT
from sysid.params import FitRecord, nominal_params
from sysid.parity_study import latest_identified

if __name__ == "__main__":
    p_id = FitRecord.from_yaml(latest_identified()).params
    nom = nominal_params()
    out = REPO_ROOT / "reports" / "diagnose"
    out.mkdir(parents=True, exist_ok=True)
    s2 = io.read_session(REPO_ROOT / "data" / "phase_a" / "S2-test", "S2")
    picks = [t for t in s2 if t.family == "task" and t.meta.get("speed") == 1.6][:1] + \
            [t for t in s2 if t.family == "fourier"][:1]
    for tr in picks:
        for name, p in (("identified", p_id), ("nominal", nom)):
            s = diagnose(tr, p, out / f"{tr.name}_{name}.png", f"diagnose: {tr.name} with the {name} model")
            print(name, tr.name, s["worst_joint"], *s["flags"], sep="\n  ")
