import numpy as np

from sysid.params import FitRecord, ParamSpace, joint_param_names, nominal_params


def test_transform_roundtrip():
    nom = nominal_params()
    names = joint_param_names(["kp", "damping", "frictionloss", "armature", "tau_max", "q0_offset"]) + ["delay_s"]
    sp = ParamSpace(names, nom)
    rng = np.random.default_rng(0)
    lo, hi = sp.bounds()
    x = rng.uniform(lo, hi)
    np.testing.assert_allclose(sp.to_x(sp.from_x(x)), x, atol=1e-12)
    np.testing.assert_allclose(sp.to_x(nom), 0.0, atol=1e-15)


def test_positive_params_stay_positive():
    sp = ParamSpace(joint_param_names(["damping"]), nominal_params())
    p = sp.from_x(np.full(5, -50.0))
    assert (p.damping > 0).all()


def test_yaml_roundtrip(tmp_path):
    p = nominal_params()
    p.kp[2] = 123.0
    rec = FitRecord(p, ["kp[elbow_flex]"], {"kp[elbow_flex]": (100.0, 150.0)}, {"code_git_sha": "abc"})
    rec.to_yaml(tmp_path / "x.yaml")
    back = FitRecord.from_yaml(tmp_path / "x.yaml")
    assert back.params.kp[2] == 123.0 and back.ci95["kp[elbow_flex]"] == (100.0, 150.0)
    assert back.meta["code_git_sha"] == "abc"
