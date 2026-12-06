"""The sphere policy's server validation, client conversions, and one real inference.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest deploy/test_sphere_policy_server.py

(The env var keeps ROS's launch_testing pytest plugin from importing every
test module in deploy/, including the pi0.5 one that needs jax.)

The last test loads the real checkpoint on the GPU and is skipped without one.
"""

import os

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from control.robot_client import CameraFrame, RobotObs, RobotState
from deploy import sphere_policy_server as srv
from deploy.sphere import preprocess as pp
from deploy.sphere.policy import SpherePolicy, StaleCameraError, UnsafeActionError, resolve_dropped

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONF = yaml.safe_load(open(os.path.join(REPO, "deploy", "testdata", "sphere_conf.yaml")))

# A plausible pose: TCP 30 cm above the table, gripper pointing down.
TCP_POS = np.array([0.5, 0.0, 0.30])
TCP_QUAT = Rotation.from_euler("xyz", [180, 0, 0], degrees=True).as_quat()


# ---------------------------------------------------------------- server validation
def test_dummy_request_validates():
    srv.validate_request(srv.dummy_request())


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.update(side_depth=r["side_depth"] * 1000), "max"),            # millimetres
    (lambda r: r.update(side_rgb=r["side_rgb"][:1]), "shape"),                  # one camera
    (lambda r: r.update(side_rgb=r["side_rgb"] * 255), "max"),                  # uint8 range
    (lambda r: r.update(eef_quat=r["eef_quat"] * 0.5), "unit quaternions"),
    (lambda r: r.update(side_K=r["side_K"] * 4), "224x224 K"),                 # raw-resolution K
    (lambda r: r.pop("gripper_cmd"), "missing"),
    (lambda r: r.pop("has_wrist"), "missing"),
    (lambda r: r.update(side_valid=np.zeros(2, np.float32), has_wrist=np.zeros(1, np.float32)), "every camera"),
])
def test_bad_requests_are_refused(mutate, match):
    r = srv.dummy_request()
    mutate(r)
    with pytest.raises(ValueError, match=match):
        srv.validate_request(r)


# ---------------------------------------------------------------- client
def _obs(tcp_pos=TCP_POS, tcp_quat=TCP_QUAT, cameras=True, stale=()):
    rng = np.random.default_rng(0)
    state = dict(timestamp=0.0, ee_position=np.asarray(tcp_pos, float),
                 ee_quat_xyzw=np.asarray(tcp_quat, float),
                 joint_values=np.zeros(7), gripper_value=1.0)
    if not cameras:
        return RobotState(**state)
    cams = {}
    for name in ("cam1", "agentview", "inhand"):
        if name in stale:
            cams[name] = CameraFrame(stale=True, age_s=3.0)
            continue
        rgb = rng.integers(0, 255, (270, 480, 3), dtype=np.uint8)
        depth = None if name == "inhand" else np.full((270, 480), 900, np.uint16)
        cams[name] = CameraFrame(rgb=rgb, depth=depth, age_s=0.01)
    return RobotObs(**state, cameras=cams, camera_names=list(cams), inhand_camera="inhand")


class StubClient:
    """Stands in for the websocket client: returns a fixed chunk."""

    def __init__(self, action, pred=None):
        self.action = np.asarray(action, float)
        self.pred = pred if pred is not None else np.concatenate(
            [self.action[:1], self.action, np.repeat(self.action[-1:], 7, 0)])
        self.requests = []

    def infer(self, req):
        if req.get("reset"):
            return {"reset": True}
        self.requests.append(req)
        return {"action": self.action, "action_pred": self.pred, "infer_ms": 1.0}


def _policy(**kw):
    p = SpherePolicy(CONF, REPO, table_z=0.01, connect=False, **kw)
    return p


def _chunk_from_tcp(policy, tcp_positions, grip=-1.0):
    """8 policy steps whose TCPs are the given positions (orientation fixed)."""
    out = []
    for pos in tcp_positions:
        T_tcp = pp.pose_to_T(pos, TCP_QUAT)
        T_W = pp.shift_T(policy.table_z) @ T_tcp @ policy.T_tcp_cam4
        out.append(np.concatenate([T_W[:3, 3], pp.R_to_rot6d(T_W[:3, :3]), [grip]]))
    return np.stack(out)


def test_request_matches_server_contract():
    p = _policy()
    p.reset()
    p.push_tick(_obs())
    req = p.build_request(_obs())
    clean = srv.validate_request(req)
    # Rollout start: t-1 duplicates t, as the dataset clamps at a run start.
    np.testing.assert_array_equal(clean["eef_pos"][0], clean["eef_pos"][1])
    # The eef is the wrist camera in W, not the TCP.
    T = pp.cam4_W_from_tcp(TCP_POS, TCP_QUAT, p.T_tcp_cam4, 0.01)
    np.testing.assert_allclose(clean["eef_pos"][1], T[:3, 3], atol=1e-6)
    # Side extrinsics carry the same table shift.
    C = pp.load_calib(p.calib_path)
    np.testing.assert_allclose(clean["side_E"][0][2, 3], C["cam1"]["E"][2, 3] - 0.01, atol=1e-6)
    np.testing.assert_allclose(clean["side_depth"][0][100, 100], 0.9, atol=1e-6)
    assert clean["gripper_cmd"].tolist() == [-1.0, -1.0]        # starts open


def test_identity_action_holds_and_action0_is_skipped():
    p = _policy()
    steps = [TCP_POS + [0.0, 0.0, 0.0]] + [TCP_POS + [0.002 * k, 0, 0] for k in range(1, 8)]
    p.client = StubClient(_chunk_from_tcp(p, steps))
    p.reset()
    a = p.predict_action(_obs())
    # action[0] (the current pose) is skipped: the first command is action[1].
    np.testing.assert_allclose(a.tcp_position, TCP_POS + [0.002, 0, 0], atol=1e-9)
    np.testing.assert_allclose(Rotation.from_quat(a.tcp_quat_xyzw).as_matrix(),
                               Rotation.from_quat(TCP_QUAT).as_matrix(), atol=1e-9)
    assert a.gripper == 1.0 and not a.limited
    for _ in range(6):
        a = p.predict_action(_obs(cameras=False))     # replaying the chunk needs no frames
    np.testing.assert_allclose(a.tcp_position, TCP_POS + [0.014, 0, 0], atol=1e-9)
    assert p.needs_inference


def test_gripper_close_feeds_back_into_history():
    p = _policy()
    p.client = StubClient(_chunk_from_tcp(p, [TCP_POS] * 8, grip=+1.0))
    p.reset()
    a = p.predict_action(_obs())
    assert a.gripper == 0.0                        # crisp closed
    for _ in range(6):
        p.predict_action(_obs(cameras=False))
    p.predict_action(_obs())                       # the next request
    assert p.client.requests[-1]["gripper_cmd"].tolist() == [1.0, 1.0]


def test_step_cap_and_far_chunk_refused():
    p = _policy(max_step_m=0.01)
    p.client = StubClient(_chunk_from_tcp(p, [TCP_POS] + [TCP_POS + [0.05, 0, 0]] * 7))
    p.reset()
    a = p.predict_action(_obs())
    assert "max_step_m" in a.limited
    np.testing.assert_allclose(a.step_m, 0.01, atol=1e-9)

    p = _policy()
    p.client = StubClient(_chunk_from_tcp(p, [TCP_POS] + [TCP_POS + [0.5, 0, 0]] * 7))
    p.reset()
    with pytest.raises(UnsafeActionError):
        p.predict_action(_obs())


def test_workspace_keeps_fingertip_above_table():
    p = _policy()
    low = TCP_POS - [0, 0, 0.29]            # fingertip would be ~10 cm under the table
    steps = [TCP_POS] + [TCP_POS + (low - TCP_POS) * k / 7 for k in range(1, 8)]
    p.client = StubClient(_chunk_from_tcp(p, steps))
    p.max_step_m = 1.0
    p.reset()
    for _ in range(7):
        a = p.predict_action(_obs() if p.needs_inference else _obs(cameras=False))
    tip = (pp.pose_to_T(a.tcp_position, a.tcp_quat_xyzw) @ p.T_tcp_tip)[:3, 3]
    assert tip[2] >= CONF["workspace"]["z"][0] - 1e-9
    assert "workspace" in a.limited


def test_stale_camera_raises():
    p = _policy()
    p.client = StubClient(_chunk_from_tcp(p, [TCP_POS] * 8))
    p.reset()
    with pytest.raises(StaleCameraError, match="agentview"):
        p.predict_action(_obs(stale=("agentview",)))


# ---------------------------------------------------------------- camera drop
def test_resolve_dropped():
    assert resolve_dropped(CONF, ["cam3", "agentview", "inhand"]) == ("agentview", "inhand")
    with pytest.raises(ValueError, match="unknown camera"):
        resolve_dropped(CONF, ["cam2"])
    with pytest.raises(ValueError, match="every camera"):
        resolve_dropped(CONF, ["cam1", "cam3", "cam4"])


def test_drop_side_camera_masks_only_that_slot():
    full, p = _policy(), _policy(drop_cameras=["cam1"])
    for x in (full, p):
        x.reset()
        x.push_tick(_obs())
    ref, r = srv.validate_request(full.build_request(_obs())), srv.validate_request(p.build_request(_obs()))
    assert r["side_valid"].tolist() == [0.0, 1.0] and r["has_wrist"].tolist() == [1.0]
    assert r["side_rgb"][0].max() == 0 and r["side_depth"][0].max() == 0
    for k in ("side_rgb", "side_depth"):
        np.testing.assert_array_equal(r[k][1], ref[k][1])
    np.testing.assert_array_equal(r["wrist_rgb"], ref["wrist_rgb"])
    np.testing.assert_array_equal(r["eef_pos"], ref["eef_pos"])


def test_drop_wrist_masks_it():
    p = _policy(drop_cameras=["inhand"])
    p.reset()
    p.push_tick(_obs())
    r = srv.validate_request(p.build_request(_obs()))
    assert r["has_wrist"].tolist() == [0.0] and r["wrist_rgb"].max() == 0
    assert r["side_valid"].tolist() == [1.0, 1.0]


def test_dropped_camera_may_go_stale_but_others_may_not():
    p = _policy(drop_cameras=["agentview"])
    p.client = StubClient(_chunk_from_tcp(p, [TCP_POS] * 8))
    p.reset()
    p.predict_action(_obs(stale=("agentview",)))
    p = _policy(drop_cameras=["agentview"])
    p.client = StubClient(_chunk_from_tcp(p, [TCP_POS] * 8))
    p.reset()
    with pytest.raises(StaleCameraError, match="cam1"):
        p.predict_action(_obs(stale=("cam1",)))


# ---------------------------------------------------------------- the real model
REAL_CONFIGS = {}   # config -> checkpoint epoch; the sensor-depth checkpoints these checked are retired
INSTRUCTIONS = {"coffee_dp3": "make a cup of coffee", "party_host_human": "sort the candies"}  # language checkpoints


@pytest.fixture(scope="module", params=list(REAL_CONFIGS))
def real_server(request):
    conf = yaml.safe_load(open(os.path.join(REPO, "config", "policy_deploy", request.param)))
    if not os.path.exists(os.path.join(REPO, conf["checkpoint"])):
        pytest.skip("no checkpoint")
    torch = pytest.importorskip("torch")
    pytest.importorskip("healpy")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    server = srv.SphereServerPolicy(os.path.join(REPO, conf["checkpoint"]), "cuda",
                                    calib_hash=pp.calib_hash(),
                                    seed=0)
    assert server.metadata["task"] == conf["task"]
    assert server.metadata["epoch"] == REAL_CONFIGS[request.param]
    return server


def _seeded_action(server, req):
    server.n_inferences = 0         # the sampler's seed is seed + n_inferences
    return server.infer(req)["action_pred"]


@pytest.mark.parametrize("sides,wrist", [((0,), False), ((1,), False), ((), True), ((0, 1), False)])
def test_masked_camera_cannot_reach_the_actions(real_server, sides, wrist):
    """Same seed: a masked camera's pixels change nothing; the mask itself changes the plan."""
    rng = np.random.default_rng(1)
    base = srv.dummy_request(rng)
    base["side_depth"] = rng.uniform(0.5, 1.2, base["side_depth"].shape).astype(np.float32)

    masked = {k: v.copy() for k, v in base.items()}
    masked["side_valid"][list(sides)] = 0.0
    masked["has_wrist"][0] = 0.0 if wrist else 1.0

    scrambled = {k: v.copy() for k, v in masked.items()}
    for j in sides:
        scrambled["side_rgb"][j] = rng.random(scrambled["side_rgb"][j].shape, dtype=np.float32)
        scrambled["side_depth"][j] = rng.uniform(0.5, 1.2, scrambled["side_depth"][j].shape)
    if wrist:
        scrambled["wrist_rgb"] = rng.random(scrambled["wrist_rgb"].shape, dtype=np.float32)

    a_masked = _seeded_action(real_server, masked)
    # Not exact: identical requests with one seed already vary on the GPU, by up to
    # ~0.5 mm in position, ~0.003 in rot6d and ~0.03 in the gripper channel.
    leak = np.abs(_seeded_action(real_server, scrambled) - a_masked)
    assert leak[:, :3].max() < 1.5e-3 and leak[:, 3:9].max() < 0.01 and leak[:, 9].max() < 0.1
    # A mask that was ignored would leave the plan on top of the unmasked one.
    effect = np.abs(_seeded_action(real_server, base) - a_masked)
    assert effect[:, :3].max() > 2e-3
    assert np.all(np.isfinite(a_masked))


def test_wrist_pixels_reach_the_plan_when_enabled(real_server):
    """Same seed, has_wrist 1: the wrist image's content changes the plan, beyond GPU noise."""
    rng = np.random.default_rng(2)
    req = srv.dummy_request(rng)
    req["side_depth"] = rng.uniform(0.5, 1.2, req["side_depth"].shape).astype(np.float32)
    other = {k: v.copy() for k, v in req.items()}
    other["wrist_rgb"] = rng.random(other["wrist_rgb"].shape, dtype=np.float32)
    assert np.abs(_seeded_action(real_server, req) - _seeded_action(real_server, other))[:, :3].max() > 2e-3


def test_instruction_reaches_the_policy(real_server):
    """Same seed: a language checkpoint's plan depends on its instruction, and a request can override the fixed one."""
    req = srv.dummy_request()
    if real_server.instruction is None:
        assert real_server.tokenizer is None
        with pytest.raises(ValueError, match="no text encoder"):
            real_server.infer({**req, "instruction": "open the drawer"})
        return
    assert real_server.instruction == INSTRUCTIONS[real_server.metadata["task"]]
    assert real_server.metadata["instruction_source"] == "checkpoint" and real_server.metadata["language"]
    assert real_server.infer(req)["instruction"] == real_server.instruction
    assert real_server.infer({**req, "instruction": "open the drawer"})["instruction"] == "open the drawer"
    with_text = _seeded_action(real_server, req)
    same = _seeded_action(real_server, {**req, "instruction": real_server.instruction})
    other = _seeded_action(real_server, {**req, "instruction": "open the drawer"})
    assert np.abs(with_text - other)[:, :3].max() > 10 * np.abs(with_text - same)[:, :3].max()
    assert np.abs(with_text - other)[:, :3].max() > 2e-3


def test_client_sends_its_instruction_and_needs_a_language_server(monkeypatch):
    import sys
    import types

    p = SpherePolicy(CONF, REPO, table_z=0.01, connect=False, instruction="  open the drawer ")
    assert p.instruction == "open the drawer"
    assert SpherePolicy(CONF, REPO, table_z=0.01, connect=False).instruction is None

    def client(meta):
        class Client:
            def __init__(self, host, port):
                pass

            def get_server_metadata(self):
                return {"policy": "sphere", "task": CONF.get("task"), **meta}
        return Client

    class Sock:
        def settimeout(self, t): pass
        def connect(self, addr): pass
        def close(self): pass

    import socket
    monkeypatch.setattr(socket, "socket", lambda *a, **k: Sock())
    mod = types.ModuleType("openpi_client.websocket_client_policy")
    pkg = types.ModuleType("openpi_client")
    pkg.websocket_client_policy = mod
    monkeypatch.setitem(sys.modules, "openpi_client", pkg)
    monkeypatch.setitem(sys.modules, "openpi_client.websocket_client_policy", mod)
    mod.WebsocketClientPolicy = client({"language": False})
    with pytest.raises(ConnectionError, match="takes no instruction"):
        SpherePolicy(CONF, REPO, table_z=0.01, connect=True, instruction="open the drawer")
    mod.WebsocketClientPolicy = client({"language": True, "instruction": None})
    with pytest.raises(ConnectionError, match="no fixed instruction"):
        SpherePolicy(CONF, REPO, table_z=0.01, connect=True)


def test_client_refuses_a_server_running_another_task(monkeypatch):
    import sys
    import types

    class Client:
        def __init__(self, host, port):
            pass

        def get_server_metadata(self):
            return {"policy": "sphere", "task": "party_host"}

    module = types.SimpleNamespace(WebsocketClientPolicy=Client)
    monkeypatch.setitem(sys.modules, "openpi_client", types.SimpleNamespace(websocket_client_policy=module))
    monkeypatch.setitem(sys.modules, "openpi_client.websocket_client_policy", module)
    monkeypatch.setattr("socket.socket.connect", lambda self, addr: None)
    with pytest.raises(ConnectionError, match="task mismatch"):
        SpherePolicy({**CONF, "task": "coffee_dp3"}, REPO, table_z=0.01, connect=True)


def test_real_checkpoint_end_to_end(real_server):
    server = real_server
    assert server.metadata["n_action_steps"] == 8

    class Direct:
        def infer(self, req):
            return server.infer(req)

    p = _policy()
    p.client = Direct()
    p.reset()
    a = p.predict_action(_obs())
    assert p.last_response["action"].shape == (8, 10)
    assert p.last_response["action_pred"].shape == (16, 10)
    np.testing.assert_allclose(p.last_response["action"], p.last_response["action_pred"][1:9])
    # rot6d rows come back near-orthonormal; the grip channel near +-1.
    R = pp.rot6d_to_R(p.last_response["action"][:, 3:9])
    assert np.all(np.isfinite(R)) and np.all(np.isfinite(a.tcp_position))
    assert np.all(np.abs(p.last_response["action"][:, 9]) < 1.5)


# ---------------------------------------------------------------- body masks (vit_drop checkpoints)
def test_side_body_required_only_for_a_vit_drop_checkpoint():
    req = srv.dummy_request()
    assert "side_body" not in srv.validate_request(req)
    with pytest.raises(ValueError, match="side_body"):
        srv.validate_request(req, body=True)
    req = srv.dummy_request(body=True)
    r = srv.validate_request(req, body=True)
    assert r["side_body"].shape == (srv.N_SIDE, srv.SIZE, srv.SIZE) and 0 < r["side_body"].mean() < 1


def test_client_sends_the_removed_depth_as_body():
    p = _policy()
    p.send_body = True
    p.reset()
    obs = _obs()
    p.push_tick(obs)
    name = p.side_names[0]
    frame = obs.cameras[name]
    raw = np.array(frame.depth)
    masked = raw.copy()
    masked[: raw.shape[0] // 2] = 0                 # "the robot" fills the upper half
    frame.depth_unmasked, frame.depth = raw, masked
    r = p.build_request(obs)
    prep = p.side_prep[0]
    want = (prep.depth_mm(raw) > 0) & (prep.depth_mm(masked) == 0)
    assert want.any() and np.array_equal(r["side_body"][0] > 0.5, want)
    assert not r["side_body"][1:].any()             # the other cameras were not masked
    assert np.array_equal(r["side_depth"][0] > 0, prep.depth_mm(masked) > 0)
    p.send_body = False
    assert "side_body" not in p.build_request(obs)
