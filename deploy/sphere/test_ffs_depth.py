"""Checks for deploy/sphere/ffs_depth.py (the pod policies' FFS side depth).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest deploy/sphere/test_ffs_depth.py -q

The geometry tests need only numpy / OpenCV (+ torch with CUDA for register_gpu).
The episode test replays frames of a recorded human demo through the deploy
path and compares them with what the training shard stored for the same tick;
it is skipped unless the demo, the shard excerpt and Fast-FoundationStereo are
all on this machine:

    episodes/coffee_pod_insertion_human/episode_001/
    third_party/egoNPC/outputs/policy_deploy/pod_shard_episode_001.npz
        (episode_001 of npc_single/pod_insertion/shard/pod_insertion_human.hdf5)
"""

import io
import json
import os
import types

import numpy as np
import pytest

from deploy.sphere import ffs_depth as fd
from deploy.sphere import preprocess as pp

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EPISODE = os.path.join(REPO, "episodes", "coffee_pod_insertion_human", "episode_001")
SHARD = os.path.join(REPO, "third_party", "egoNPC", "outputs", "policy_deploy", "pod_shard_episode_001.npz")
CAMS = [("cam1", "cam1"), ("cam2", "cam2"), ("agentview", "cam3")]   # server name, calibration entry; shard order


def _calib():
    return fd.StereoCalib(
        K_ir=np.array([[430.9, 0, 428.0], [0, 430.9, 239.2], [0, 0, 1.0]]), baseline=0.095,
        R_ir2col=np.array([[1, -0.0012, 0.0014], [0.0012, 1, 0.0032], [-0.0014, -0.0032, 1.0]]),
        t_ir2col=np.array([-0.0592, 0.0, 0.0003]),
        K_col=np.array([[421.7, 0, 421.9], [0, 421.3, 237.9], [0, 0, 1.0]]),
        dist_col=np.array([-0.0557, 0.0689, -0.001, 0.0003, -0.0219]))


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def test_small_matches_pod_to_duo():
    import cv2

    rng = np.random.default_rng(0)
    im = rng.integers(0, 255, (480, 848, 3), dtype=np.uint8)
    assert np.array_equal(fd.small(im), cv2.resize(im, (480, 272), interpolation=cv2.INTER_AREA)[1:271])
    d = rng.integers(0, 3000, (480, 848), dtype=np.uint16)
    assert np.array_equal(fd.small(d, nearest=True),
                          cv2.resize(d, (480, 272), interpolation=cv2.INTER_NEAREST)[1:271])
    assert fd.small(im[:270, :480]).shape == (270, 480, 3)      # already small: passes through
    with pytest.raises(ValueError):
        fd.small(im[:360, :640])


def test_register_flat_wall():
    """A constant disparity is a wall at fx * B / d; registration keeps that depth."""
    c = _calib()
    disp = np.full((480, 848), 40.0, np.float32)
    z_mm = c.K_ir[0, 0] * c.baseline / 40.0 * 1000
    d = fd.register(disp, c.K_ir, c.baseline, c.R_ir2col, c.t_ir2col, c.K_col, c.dist_col, (480, 848))
    v = d[d > 0]
    assert (d > 0).mean() > 0.9 and abs(np.median(v) - z_mm) < 5


@pytest.mark.skipif(not _cuda(), reason="needs torch with CUDA")
def test_register_gpu_matches_numpy():
    import torch

    c = _calib()
    rng = np.random.default_rng(1)
    # A smooth surface, as real disparity is. (On per-pixel noise a point that lands within float error of a
    # pixel edge can fall either side and swap in an unrelated depth: a handful of pixels in 400k.)
    v, u = np.mgrid[0:480, 0:848]
    disp = (30 + 0.04 * u + 0.03 * v + 5 * np.sin(u / 40.0)).astype(np.float32)
    disp[rng.random(disp.shape) < 0.1] = 0
    ref = fd.register(disp, c.K_ir, c.baseline, c.R_ir2col, c.t_ir2col, c.K_col, c.dist_col, (480, 848))
    got = fd.register_gpu(torch.from_numpy(disp).cuda(), c, (480, 848))
    diff = np.abs(ref.astype(int) - got.astype(int))
    assert diff.max() <= 1 and (diff > 0).mean() < 1e-3      # a rounding tie now and then, nothing else


def _video(path):
    import cv2

    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, im = cap.read()
        if not ok:
            return frames
        frames.append(im)


class _FakeRobot:
    """Serves one recorded frame the way the robot server does (GET /stereo, /frames, get_state)."""

    url, timeout = "http://fake", 1.0

    def __init__(self, frame, dc):
        import cv2

        self.sets = {}
        for cam, _ in CAMS:
            grey = lambda p: cv2.cvtColor(_video(p)[frame], cv2.COLOR_BGR2GRAY)
            self.sets[cam] = dict(rgb=cv2.cvtColor(_video(f"{EPISODE}/{cam}.mp4")[frame], cv2.COLOR_BGR2RGB),
                                  ir_left=grey(f"{EPISODE}/{cam}_ir_left.mkv"),
                                  ir_right=grey(f"{EPISODE}/{cam}_ir_right.mkv"),
                                  stamp=0.0, ts_ms=0.0, frame_no=frame)
        out = {"cameras": np.array([c for c, _ in CAMS])}
        for cam, _ in CAMS:
            c = fd.StereoCalib.from_device_json(dc[cam])
            for k in ("K_ir", "baseline", "R_ir2col", "t_ir2col", "K_col", "dist_col"):
                out[f"{cam}/{k}"] = np.asarray(getattr(c, k))
        buf = io.BytesIO()
        np.savez(buf, **out)
        self._session = types.SimpleNamespace(
            get=lambda *a, **k: types.SimpleNamespace(status_code=200, content=buf.getvalue(), text=""))

    def get_state(self):
        from control.robot_client import RobotState

        return RobotState(timestamp=0.0, ee_position=np.array([0.47, 0.02, 0.45]),
                          ee_quat_xyzw=np.array([1.0, 0, 0, 0]), joint_values=np.zeros(7), gripper_value=1.0)

    def get_frames(self, cams=None, ir=None, **_):
        return {c: self.sets[c] for c in cams if c in self.sets}      # no in-hand camera in a human demo


@pytest.mark.skipif(not (_cuda() and os.path.isdir(EPISODE) and os.path.exists(SHARD)
                         and os.path.isdir(fd.FFS_REPO)),
                    reason="needs the recorded demo, the shard excerpt, FFS and a GPU")
def test_live_path_reproduces_the_training_shard():
    """Recorded frames -> FfsObsSource -> CameraPrep == what the prep stored for the same tick."""
    import cv2

    z = np.load(SHARD, allow_pickle=True)
    dc = json.load(open(f"{EPISODE}/device_calibration.json"))
    C = pp.load_calib(f"{EPISODE}/camera_info.yaml")
    conf = {"side_cameras": [{"name": n, "calibration": c} for n, c in CAMS],
            "wrist_camera": {"name": "inhand", "calibration": "cam4"}}
    tick = 40
    source = fd.FfsObsSource(_FakeRobot(int(z["frame_index"][tick]), dc), conf)
    obs = source.get_obs()
    assert obs.ready_cameras == [n for n, _ in CAMS] and obs.rgb("inhand") is None
    lens = z["jpg_lens"]
    off = np.r_[0, np.cumsum(lens.ravel())]
    for i, (name, cal) in enumerate(CAMS):
        prep = pp.CameraPrep(C[cal], 1.5)
        assert obs.rgb(name).shape == (270, 480, 3) and obs.depth(name).shape == (270, 480)
        # colour: the live frame is the mp4 frame, so the 224 image must be the shard's JPEG exactly
        j = i * lens.shape[1] + tick
        ref = cv2.cvtColor(cv2.imdecode(z["jpg_blob"][off[j]:off[j + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        assert np.array_equal(np.rint(prep.rgb(obs.rgb(name)) * 255).astype(np.uint8), ref.transpose(2, 0, 1))
        # depth: FFS is not bit-reproducible across GPUs; the pixels that differ are off by a millimetre or two
        got, want = prep.depth_mm(obs.depth(name)).astype(int), z["side_depth"][i, tick].astype(int)
        assert ((got > 0) == (want > 0)).mean() > 0.999
        err = np.abs(got - want)[(got > 0) & (want > 0)]
        assert (err == 0).mean() > 0.9 and np.percentile(err, 99) <= 3
    # the calibration that goes into the request is the shard's
    assert np.allclose(np.stack([pp.CameraPrep(C[c], 1.5).K for _, c in CAMS]), z["side_K"], atol=1e-4)
    S = pp.shift_T(float(z["attr_table_z"]))
    assert np.allclose(np.stack([S @ C[c]["E"] for _, c in CAMS]), z["side_E"], atol=1e-6)
