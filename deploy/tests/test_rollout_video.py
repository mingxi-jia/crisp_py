"""deploy/rollout_video.py: names, numbering, and the recorder against a fake robot server."""

import json
import time
import types

import numpy as np
import pytest

from deploy import rollout_video as rv


@pytest.mark.parametrize("ckpt, title", [
    ("third_party/egoNPC/outputs/policy_deploy/vla1_ph_n40_s0/checkpoints/epoch_0200.ckpt", "vla1_ph_n40_s0_epoch_0200"),
    ("/abs/p5s_ph_n40_e100_s0/checkpoints/epoch_0100_ema.ckpt", "p5s_ph_n40_e100_s0_epoch_0100_ema"),
    ("third_party/egoNPC/outputs/policy_deploy/pi05_ph_human_d3_2_n40_b64_25k/24999", "pi05_ph_human_d3_2_n40_b64_25k_24999"),
    ("third_party/egoNPC/outputs/policy_deploy/pi05_ph_human_d3_2_n40_b64_25k/24999/", "pi05_ph_human_d3_2_n40_b64_25k_24999"),
    ("outputs/policy_deploy/party_host_sphere_1105_human_20/latest.ckpt", "party_host_sphere_1105_human_20_latest"),
])
def test_checkpoint_title(ckpt, title):
    assert rv.checkpoint_title(ckpt) == title


def test_sanitize():
    assert rv.sanitize(" candy left/bowl ") == "candy_left_bowl"
    assert rv.sanitize("try#2: fast") == "try_2_fast"
    with pytest.raises(ValueError):
        rv.sanitize(" / ")


def test_next_rollout_dir(tmp_path):
    assert rv.next_rollout_dir(tmp_path, "a").name == "a_001"
    assert rv.next_rollout_dir(tmp_path, "a").name == "a_002"
    assert rv.next_rollout_dir(tmp_path, "b").name == "b_001"
    (tmp_path / "a_010").mkdir()
    assert rv.next_rollout_dir(tmp_path, "a").name == "a_011"     # after the highest, never reuses a gap
    (tmp_path / "a_b_001").mkdir()                                  # another title's folder does not count
    assert rv.next_rollout_dir(tmp_path, "a_b").name == "a_b_002"
    assert rv.next_rollout_dir(tmp_path, "a").name == "a_012"


class FakeClient:
    """RobotClient.get_obs stand-in: cam1 goes stale for frames 3..5, inhand is a different size."""

    def __init__(self, url):
        self.n = 0

    def get_obs(self, include_depth=True):
        assert include_depth is False
        self.n += 1
        mk = lambda h, w, v: types.SimpleNamespace(rgb=np.full((h, w, 3), v % 255, np.uint8), stale=False)
        cams = {"cam1": mk(270, 480, self.n), "inhand": mk(240, 424, 3 * self.n)}
        if 3 <= self.n <= 5:
            cams["cam1"] = types.SimpleNamespace(rgb=None, stale=True)
        return types.SimpleNamespace(cameras=cams, ee_position=np.array([0.5, 0.0, 0.3]),
                                     ee_quat_xyzw=np.array([1.0, 0, 0, 0]), gripper_value=1.0)


def test_recorder(tmp_path, monkeypatch):
    av = pytest.importorskip("av")
    import control.robot_client as rc

    monkeypatch.setattr(rc, "RobotClient", FakeClient)
    d = rv.next_rollout_dir(tmp_path, "t")
    rec = rv.RolloutRecorder("http://fake", ["cam1", "inhand"], d, fps=30.0, info={"title": "t"}).start()
    assert json.load(open(d / "rollout.json"))["status"] == "recording"
    time.sleep(0.6)
    rec.stop("stopped by user", {"ticks": 7})
    rec.stop("stopped by user")                                    # second stop is harmless
    n = rec.n_frames
    assert n >= 8 and rec.error is None
    meta = json.load(open(d / "rollout.json"))
    assert meta["status"] == "stopped by user" and meta["ticks"] == 7 and meta["title"] == "t"
    assert meta["n_frames"] == n and meta["stale_frames"]["cam1"] == 3 and meta["stale_frames"]["inhand"] == 0
    rows = np.load(d / "frames.npz")
    assert rows["t"].shape == (n,) and rows["stale"].shape == (n, 2) and rows["tcp_pos"].shape == (n, 3)
    for name, (h, w) in {"cam1": (270, 480), "inhand": (240, 424)}.items():
        with av.open(str(d / f"{name}.mp4")) as c:
            frames = list(c.decode(video=0))
        assert len(frames) == n and (frames[0].height, frames[0].width) == (h, w)
