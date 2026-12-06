"""deploy/sphere/robot_mask.py against config/robot_mask_model.npz. No robot needed."""

import types

import cv2
import numpy as np
import pytest
import yaml

from control.projection import Chain
from deploy.sphere import preprocess as pp
from deploy.sphere import robot_mask as rm

REPO = rm.REPO
Q = np.array([0.1, -0.5, 0.2, -2.2, 0.1, 1.8, 0.9])
CONF = yaml.safe_load(open(REPO / "config" / "policy_deploy" / "pod_cotrain_setfrz.yaml"))


@pytest.fixture(scope="module")
def model():
    return rm.RobotModel()


def deepest(model, name, T):
    """The point deepest inside a body, in the base frame."""
    b = model.bodies[name]
    ijk = np.array(np.unravel_index(np.argmin(b.sdf), b.sdf.shape))
    return T[:3, :3] @ (b.origin + (ijk + 0.5) * b.voxel) + T[:3, 3]


def test_link_fk_matches_the_chain():
    arm = rm.ArmLinks()
    assert arm.names[-1] == rm.FLANGE and arm.names[:2] == ["fr3_link0", "fr3_link1"]
    T = arm.poses(Q)[rm.FLANGE] @ rm.flange_T_tcp()
    assert np.allclose(T, Chain.from_urdf().fk(Q), atol=1e-9)


def test_every_body_is_found_and_far_points_are_not(model):
    link = model.arm.poses(Q)
    names = [n for n in model.bodies if not n.startswith("gripper_fingers_")] + model.finger_bodies(0.0)
    P = np.array([deepest(model, n, link[model.frames[n]]) for n in names])
    assert model.near(P, Q, closed=0.0, margin=0.0).all()
    far = np.array([[2.0, 2.0, 2.0], [0.6, 0.6, 0.0], [-1.0, 0.0, 0.5]])
    assert not model.near(far, Q, closed=0.0, margin=0.05).any()
    with pytest.raises(ValueError):
        model.near(far, Q, margin=model.pad + 0.01)


def test_margin_grows_the_robot(model):
    T = model.arm.poses(Q)["fr3_link4"]
    b = model.bodies["fr3_link4"]
    ijk = np.argwhere((b.sdf > 0.008) & (b.sdf < 0.012))[0]          # about 1 cm off link 4's surface
    p = (T[:3, :3] @ (b.origin + (ijk + 0.5) * b.voxel) + T[:3, 3])[None]
    assert not model.near(p, Q, margin=0.0)[0]
    assert model.near(p, Q, margin=0.02)[0]


def test_fingers_follow_the_gripper_reading(model):
    assert model.finger_bodies(0.0) == ["gripper_fingers_0"]
    assert model.finger_bodies(1.0) == [f"gripper_fingers_{len(model.openings) - 1}"]
    assert len(model.finger_bodies(None)) == len(model.openings)      # unknown: every opening
    link = model.arm.poses(Q)[rm.FLANGE]
    tip = (link @ rm.flange_T_tcp() @ np.array([0, 0, 0.09, 1.0]))[:3][None]   # between the closed pads
    assert model.near(tip, Q, closed=1.0, margin=0.01)[0]
    assert not model.near(tip, Q, closed=1.0, margin=0.01, keep_fingers=True)[0]
    open_pad = model.near(tip, Q, closed=0.0, margin=0.0)[0]
    assert not open_pad                                               # open: nothing on the axis there


def test_wrist_camera_box():
    T_tcp_cam = pp.load_calib()[CONF["wrist_camera"]["calibration"]]["E"]
    with_cam, without = rm.RobotModel(T_tcp_cam=T_tcp_cam), rm.RobotModel()
    T = with_cam.arm.poses(Q)[rm.FLANGE] @ rm.flange_T_tcp() @ T_tcp_cam
    p = (T @ np.array([0.04, 0.0, -0.02, 1.0]))[:3][None]             # inside the camera body, off its centre
    assert with_cam.near(p, Q, closed=0.0, margin=0.0)[0]
    assert not without.near(p, Q, closed=0.0, margin=0.0)[0]


def test_depth_mask_and_apply(model):
    mask = rm.RobotDepthMask(CONF, REPO, margin_m=0.01)
    C = pp.load_calib()
    q = np.array([0.137, -0.100, -0.064, -2.240, -0.089, 2.193, 0.360])          # a pose over the table, in every side camera's view
    P = deepest(model, "gripper_palm", model.arm.poses(q)[rm.FLANGE])
    seen = 0
    for c in CONF["side_cameras"]:
        cal = C[c["calibration"]]
        p_cam = np.linalg.inv(cal["E"]) @ np.append(P, 1.0)
        uv = cv2.projectPoints(p_cam[:3].reshape(1, 1, 3), np.zeros(3), np.zeros(3), cal["K"], cal["d"])[0].ravel()
        u, v = int(round(uv[0])), int(round(uv[1]))
        if p_cam[2] <= 0 or not (0 <= u < cal["w"] and 0 <= v < cal["h"]):
            continue
        seen += 1
        depth = np.full((cal["h"], cal["w"]), 60000, np.uint16)       # 60 m: nowhere near the robot
        depth[0, 0] = 0                                               # no depth stays no depth
        depth[v, u] = int(round(p_cam[2] * 1000))
        m = mask.mask(c["name"], depth, q, 0.0)
        assert m[v, u] and m.sum() == 1

        frame = types.SimpleNamespace(depth=depth, rgb=None)
        obs = types.SimpleNamespace(cameras={c["name"]: frame}, joint_values=q, gripper_value=0.0)
        mask.apply(obs)
        assert frame.depth[v, u] == 0 and depth[v, u] != 0            # a new array; the source is untouched
        assert (frame.depth != depth).sum() == 1
        with pytest.raises(ValueError):
            mask.mask(c["name"], depth[:100], q, 0.0)
    assert seen, "the test point is in no side camera's view"
    assert "margin 10 mm" in mask.describe()


def test_deploy_flags(monkeypatch):
    import sys

    from deploy import deploy_sphere as ds

    monkeypatch.setattr(sys, "argv", ["x", "--config", "c.yaml"])
    assert ds.parse_args().mask_robot is False
    monkeypatch.setattr(sys, "argv", ["x", "--config", "c.yaml", "--mask-robot", "--mask-robot-margin-mm", "25", "--mask-robot-keep-fingers"])
    a = ds.parse_args()
    assert a.mask_robot and a.mask_robot_margin_mm == 25.0 and a.mask_robot_keep_fingers


def test_trained_mask_from_the_config(monkeypatch):
    """A config with a robot_mask block: the training's point model, on without a flag."""
    import os
    import sys

    from deploy import deploy_sphere as ds

    conf = yaml.safe_load(open(REPO / "config" / "policy_deploy" / "candy_cotrain_rmask_setfrz.yaml"))
    m = conf["robot_mask"]
    assert (m["model"], m["margin_m"], m["keep_fingers"]) == ("duo_points", 0.04, True)
    monkeypatch.setattr(sys, "argv", ["x", "--config", "c.yaml", "--no-mask-robot"])
    assert ds.parse_args().no_mask_robot
    with pytest.raises(ValueError):
        rm.from_conf({**conf, "robot_mask": {**m, "model": "other"}}, REPO)
    if not os.path.isfile(os.path.join(os.path.expanduser(m["robot_filter"]), "arm_segmentor.py")):
        pytest.skip("DUO robot_filter not on this machine")
    mask = rm.from_conf(conf, REPO)
    rob = mask.model.seg.get_robot_pcd(Q, 0.0, exclude_patterns=["finger", "knuckle"])
    P = np.concatenate([rob[::50] + [0, 0, 0.03], rob[:1] + [0, 0, 1.0], [[2.0, 2.0, 2.0]]])
    hit = mask.model.near(P, Q, None, mask.margin, mask.keep_fingers)
    assert hit[:-2].all() and not hit[-2:].any()
    assert mask.model.near(P, Q, 1.0, mask.margin, True).tolist() == hit.tolist()    # fingers kept: the gripper reading is unused
    with pytest.raises(ValueError):
        mask.model.near(P, np.full(7, np.nan))
