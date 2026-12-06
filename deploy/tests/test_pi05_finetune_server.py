"""deploy/pi05_finetune_server.py against a fake model, plus an optional replay.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest deploy/test_pi05_finetune_server.py

The replay needs a real checkpoint with its eval files, and openpi's venv:

    <checkpoint>/eval_val.npz         from the export directory
    <checkpoint>/eval/pred_val.npz    from pi05_party_host.py predict
    third_party/openpi/.venv/bin/python -m pytest deploy/test_pi05_finetune_server.py -k replay -s
"""

import glob
import os

import cv2
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from deploy.pi05_finetune_server import (EXTRA_IMAGES_KEY, ExtraImageSlots, Pi05FinetunePolicy, check_conf,
                                         load_train_config, pose_row, used_cameras, warmup_request)
from deploy.sphere import preprocess as pp
from deploy.sphere.policy import SpherePolicy
from deploy.sphere_policy_server import dummy_request, validate_request
from deploy.tests.test_sphere_policy_server import _obs

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = sorted(glob.glob(os.path.join(REPO, "config", "policy_deploy", "pi05_*.yaml")))


def _conf(**over) -> dict:
    conf = {
        "task": "some_task",
        "openpi_config": {"file": "unused.py", "factory": "unused"},
        "prompt": "do the thing",
        "inputs": {"observation/a": "cam1", "observation/b": "agentview"},
        "image_size": [126, 224],
        "state_key": "observation/state",
        "side_cameras": [{"name": "cam1", "calibration": "cam1"}, {"name": "agentview", "calibration": "cam3"}],
        "wrist_camera": {"name": "inhand", "calibration": "cam4"},
        "drop_cameras": ["inhand"],
    }
    conf.update(over)
    return conf


class FakeModel:
    """Rows are t+1, t+2, ...: row k's position is (k + 1) metres along x, recognisable after alignment."""

    def __init__(self, shape=(16, 10)):
        self.shape = shape
        self.seen = []
        self.resets = 0

    def infer(self, obs):
        self.seen.append(obs)
        plan = np.zeros(self.shape)
        if len(self.shape) == 2:
            plan[:, 0] = np.arange(1, self.shape[0] + 1)
        return {"actions": plan}

    def reset(self):
        self.resets += 1


def _request(conf=None, **over) -> dict:
    req = warmup_request(conf or _conf())
    req.update(over)
    return req


# ---------------------------------------------------------------- inputs
def test_images_go_to_the_right_keys_resized_as_the_export_did():
    model = FakeModel()
    req = _request()
    req["side_rgb"][0] = 0.25
    req["side_rgb"][1] = np.random.default_rng(1).random((3, 224, 224), dtype=np.float32)
    Pi05FinetunePolicy(model, _conf()).infer(req)
    seen = model.seen[0]
    assert seen["observation/a"].dtype == np.uint8 and seen["observation/a"].shape == (126, 224, 3)
    assert np.all(seen["observation/a"] == 64)      # slot 0 (cam1), round(0.25 * 255)
    # The training export: uint8 RGB 224 x 224 -> cv2.resize to (224, 126), INTER_AREA.
    full = np.round(255 * req["side_rgb"][1].transpose(1, 2, 0)).astype(np.uint8)
    np.testing.assert_array_equal(seen["observation/b"], cv2.resize(full, (224, 126), interpolation=cv2.INTER_AREA))
    assert seen["prompt"] == "do the thing"


def test_a_squeezed_checkpoint_gets_the_224_frame_untouched():
    model = FakeModel()
    req = _request()
    Pi05FinetunePolicy(model, _conf(image_size=[224, 224])).infer(req)
    expected = np.round(255 * req["side_rgb"][0].transpose(1, 2, 0)).astype(np.uint8)
    np.testing.assert_array_equal(model.seen[0]["observation/a"], expected)


def test_state_is_the_current_tick_as_position_rot6d_rows_gripper():
    model = FakeModel()
    q0, q1 = Rotation.from_euler("xyz", [0.1, 0.2, 0.3]), Rotation.from_euler("xyz", [1.0, -0.5, 0.2])
    req = _request(eef_pos=np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], np.float32),
                   eef_quat=np.stack([q0.as_quat(), q1.as_quat()]).astype(np.float32),
                   gripper_cmd=np.array([-1.0, 1.0], np.float32))
    Pi05FinetunePolicy(model, _conf()).infer(req)
    state = model.seen[0]["observation/state"]
    assert state.shape == (10,) and state.dtype == np.float32
    np.testing.assert_allclose(state[:3], [0.4, 0.5, 0.6], atol=1e-6)
    np.testing.assert_allclose(state[3:6], q1.as_matrix()[0], atol=1e-5)      # rows, not columns
    np.testing.assert_allclose(state[6:9], q1.as_matrix()[1], atol=1e-5)
    assert state[9] == 1.0


def test_a_wrist_input_is_supported_when_the_config_asks_for_it():
    model = FakeModel()
    conf = _conf(inputs={"observation/a": "cam1", "observation/w": "inhand"}, drop_cameras=["agentview"])
    req = _request(conf)
    req["wrist_rgb"][:] = 0.5
    Pi05FinetunePolicy(model, conf).infer(req)
    assert np.all(model.seen[0]["observation/w"] == 128)


def _training_inputs(data):
    """Like a training config's input transform: rebuilds the dict, dropping unknown keys."""
    base = data["observation/a"]
    return {"image": {"base": base, "empty": np.zeros_like(base)},
            "image_mask": {"base": np.True_, "empty": np.False_},
            "prompt": data["prompt"]}


def test_extra_slot_takes_the_camera_through_the_training_transforms():
    model = FakeModel()
    conf = _conf(extra_image_slots={"empty": "inhand"}, drop_cameras=[])
    req = _request(conf)
    assert req["has_wrist"][0] == 1.0
    req["wrist_rgb"][:] = 0.5
    Pi05FinetunePolicy(model, conf).infer(req)
    out = ExtraImageSlots([_training_inputs])(dict(model.seen[0]))
    assert np.all(out["image"]["empty"] == 128) and out["image"]["empty"].shape == (126, 224, 3)
    assert out["image_mask"]["empty"] and EXTRA_IMAGES_KEY not in out


def test_no_extra_slots_leaves_the_training_transforms_alone():
    model = FakeModel()
    Pi05FinetunePolicy(model, _conf()).infer(_request())
    assert EXTRA_IMAGES_KEY not in model.seen[0]
    out = ExtraImageSlots([_training_inputs])(dict(model.seen[0]))
    assert not out["image_mask"]["empty"] and np.all(out["image"]["empty"] == 0)


@pytest.mark.parametrize("slot,match", [("base", "already holds"), ("nope", "no slot")])
def test_extra_slot_cannot_replace_a_trained_camera_or_invent_a_slot(slot, match):
    image = np.zeros((126, 224, 3), np.uint8)
    data = {"observation/a": image, "prompt": "p", EXTRA_IMAGES_KEY: {slot: image}}
    with pytest.raises(ValueError, match=match):
        ExtraImageSlots([_training_inputs])(data)


# ---------------------------------------------------------------- outputs
def test_response_lines_up_with_the_sphere_protocol():
    req = _request()
    out = Pi05FinetunePolicy(FakeModel(), _conf()).infer(req)
    assert out["action"].shape == (8, 10) and out["action_pred"].shape == (16, 10)
    np.testing.assert_allclose(out["action"][0][:3], req["eef_pos"][1])         # tick t
    np.testing.assert_allclose(out["action_pred"][0][:3], req["eef_pos"][0])    # tick t-1
    assert out["action"][1, 0] == 1.0 and out["action"][7, 0] == 7.0            # the model's first rows
    assert out["action_pred"][2, 0] == 1.0 and out["action_pred"][15, 0] == 14.0
    np.testing.assert_array_equal(out["action"], out["action_pred"][1:9])       # as a sphere server's


def test_first_executed_step_is_the_models_first_step():
    """The real client, on the adapter: nothing of the plan is skipped or repeated."""
    conf = yaml.safe_load(open(os.path.join(REPO, "deploy", "testdata", "sphere_conf.yaml")))
    conf.update(prompt="p", inputs={"observation/a": "cam1", "observation/b": "agentview"}, image_size=[126, 224],
                drop_cameras=["inhand"],      # the model reads no wrist image here
                state_key="s", openpi_config={"file": "x", "factory": "x"})
    client = SpherePolicy(conf, REPO, table_z=0.01, connect=False)
    client.reset()
    client.push_tick(_obs())
    now = client.cam4_W(_obs())
    offsets = np.arange(1, 17)[:, None] * [0.001, 0.0, 0.0]        # 1 mm per tick: inside every cap

    class Plan(FakeModel):
        def infer(self, obs):
            r = pose_row(now[:3, 3], Rotation.from_matrix(now[:3, :3]).as_quat(), -1.0)
            plan = np.tile(r, (16, 1))
            plan[:, :3] += offsets
            return {"actions": plan}

    client.client = Pi05FinetunePolicy(Plan(), conf)
    client._history.clear()
    steps = [client.predict_action(_obs()) for _ in range(client.exec_steps)]
    T0 = client.tcp_T(_obs())
    for k, step in enumerate(steps, start=1):
        # Each step's offset is k mm along W x (no rotation); the TCP moves with the camera.
        np.testing.assert_allclose(step.tcp_position - T0[:3, 3], [0.001 * k, 0, 0], atol=2e-5)


def test_reset_does_not_run_the_model():
    model = FakeModel()
    assert Pi05FinetunePolicy(model, _conf()).infer({"reset": True}) == {"reset": True}
    assert model.resets == 1 and model.seen == []


@pytest.mark.parametrize("shape", [(15, 10), (16, 8), (16,)])
def test_refuses_output_that_is_not_an_absolute_pose_plan(shape):
    with pytest.raises(RuntimeError, match="absolute"):
        Pi05FinetunePolicy(FakeModel(shape), _conf()).infer(_request())


def test_refuses_non_finite_output():
    class Bad(FakeModel):
        def infer(self, obs):
            return {"actions": np.full((16, 10), np.nan)}

    with pytest.raises(RuntimeError, match="non-finite"):
        Pi05FinetunePolicy(Bad(), _conf()).infer(_request())


def test_a_longer_horizon_is_cut_to_the_protocol():
    out = Pi05FinetunePolicy(FakeModel((20, 10)), _conf()).infer(_request())
    assert out["action_pred"].shape == (16, 10)


# ---------------------------------------------------------------- cameras
def test_refuses_masking_a_camera_the_model_needs():
    req = _request()
    req["side_valid"][1] = 0.0
    with pytest.raises(ValueError, match="agentview.*masked"):
        Pi05FinetunePolicy(FakeModel(), _conf()).infer(req)


def test_refuses_sending_a_camera_the_model_ignores():
    req = _request()
    req["has_wrist"][0] = 1.0
    with pytest.raises(ValueError, match="inhand.*no input"):
        Pi05FinetunePolicy(FakeModel(), _conf()).infer(req)


def test_refuses_a_malformed_request():
    req = _request()
    req["side_depth"] = req["side_depth"] * 1000.0      # millimetres
    with pytest.raises(ValueError):
        Pi05FinetunePolicy(FakeModel(), _conf()).infer(req)


# ---------------------------------------------------------------- config
@pytest.mark.parametrize("over,match", [
    ({"inputs": {"a": "nope"}, "drop_cameras": ["cam1", "agentview", "inhand"]}, "nope"),
    ({"inputs": {}}, "empty"),
    ({"drop_cameras": []}, "inhand"),
    ({"drop_cameras": ["inhand", "cam1"]}, "cam1"),
    ({"image_size": [224]}, "image_size"),
    ({"extra_image_slots": {"empty": "nope"}}, "nope"),
    ({"extra_image_slots": {"empty": "inhand"}}, "inhand"),      # still in drop_cameras
])
def test_bad_configs_are_refused(over, match):
    with pytest.raises(ValueError, match=match):
        check_conf(_conf(**over))


def test_empty_drop_cameras_without_a_slot_is_refused():
    """Otherwise the in-hand image would be sent and silently thrown away."""
    with pytest.raises(ValueError, match="inhand"):
        check_conf(_conf(drop_cameras=[]))


def test_missing_config_key_is_named():
    conf = _conf()
    del conf["prompt"]
    with pytest.raises(ValueError, match="prompt"):
        check_conf(conf)


def test_training_config_file_is_loaded_and_called_with_the_args(tmp_path):
    f = tmp_path / "train_cfg.py"
    f.write_text("import dataclasses\n@dataclasses.dataclass(frozen=True)\nclass C:\n    n: int\n"
                 "def make(exp_name, n=1):\n    return exp_name, C(n)\n")
    name, c = load_train_config({"file": str(f), "factory": "make", "args": {"exp_name": "e", "n": 3}})
    assert name == "e" and c.n == 3


def test_missing_training_config_file_says_so():
    with pytest.raises(FileNotFoundError, match="third_party/README"):
        load_train_config({"file": "no/such/file.py", "factory": "x"})


@pytest.mark.parametrize("path", CONFIGS, ids=[os.path.basename(p) for p in CONFIGS])
def test_shipped_configs_work_with_the_real_client(path):
    conf = yaml.safe_load(open(path))
    check_conf(conf)
    p = SpherePolicy(conf, REPO, table_z=0.01, connect=False)
    p.reset()
    p.push_tick(_obs())
    r = validate_request(p.build_request(_obs()))
    wrist_name = conf["wrist_camera"]["name"]
    assert (r["has_wrist"][0] == 1.0) == (wrist_name in used_cameras(conf))
    assert (r["wrist_rgb"].max() > 0) == (wrist_name in used_cameras(conf))
    model = FakeModel()
    out = Pi05FinetunePolicy(model, conf).infer(r)
    assert out["action"].shape == (8, 10)
    for key, name in conf["inputs"].items():
        assert model.seen[0][key].shape == (*conf["image_size"], 3)
    # The configured run name and checkpoint directory must be the same run.
    assert conf["openpi_config"]["args"]["exp_name"] in conf["checkpoint"]
    assert f"_n{conf['openpi_config']['args']['n_train']}_" in conf["checkpoint"]


# ---------------------------------------------------------------- the real model
@pytest.mark.parametrize("path", CONFIGS, ids=[os.path.basename(p) for p in CONFIGS])
def test_replay_matches_the_training_side_predictions(path):
    """Same windows and noise as pi05_party_host.py predict, through this server's loader."""
    conf = yaml.safe_load(open(path))
    if conf.get("extra_image_slots"):
        pytest.skip("training-side predictions have no image in the extra slot")
    ckpt = os.path.join(REPO, conf["checkpoint"])
    windows, preds = os.path.join(ckpt, "eval_val.npz"), os.path.join(ckpt, "eval", "pred_val.npz")
    if not (os.path.exists(windows) and os.path.exists(preds)):
        pytest.skip("no checkpoint with eval files")
    pytest.importorskip("openpi")
    from deploy.pi05_finetune_server import load_policy

    policy = load_policy(conf, ckpt)
    d, want = np.load(windows), np.load(preds)["pred"]
    rng = np.random.default_rng(0)
    keys = list(conf["inputs"])
    errors = []
    for i in range(16):
        noise = rng.standard_normal((16, 32)).astype(np.float32)
        obs = {keys[0]: d["cam1"][i], keys[1]: d["cam3"][i], conf["state_key"]: d["state"][i],
               "prompt": conf["prompt"]}
        got = policy.policy.infer(obs, noise=noise)["actions"]
        errors.append(np.abs(got - want[i]))
    errors = np.stack(errors)
    print(f"\nreplay error, max: position {errors[..., :3].max() * 1000:.2f} mm, "
          f"rot6d {errors[..., 3:9].max():.4f}, gripper {errors[..., 9].max():.4f}")
    assert errors[..., :3].max() < 5e-3 and errors[..., 3:9].max() < 0.03 and errors[..., 9].max() < 0.1
