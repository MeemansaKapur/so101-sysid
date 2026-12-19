from sysid.parity.layers import Engines, l1_kinematic, l2_inertial, l3_joint_props
from sysid.params import nominal_params


def test_l1_l2_pass_and_l3_reports_armature_loss():
    E = Engines(nominal_params())
    assert l1_kinematic(E, n=50)["pass"]
    assert l2_inertial(E, n_cfg=10)["pass"]
    l3 = l3_joint_props(E)
    assert l3["mismatches"] and all("armature" in m for m in l3["mismatches"])
