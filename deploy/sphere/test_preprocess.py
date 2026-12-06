"""deploy/sphere/preprocess.py against the training pipeline it copies.

The reference is the egoNPC code itself (third_party/egoNPC, imported, not
re-typed), so a drift on either side fails here:

    party_host_prep.Cam / table_height / the cam4 composition
    rh20t_dataset._rot6d and the image decode
    pytorch3d rotation_6d_to_matrix (what the policy uses for rot6d)

    python -m pytest deploy/sphere/test_preprocess.py
"""

import os
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from deploy.sphere import preprocess as pp

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EGONPC = os.path.join(REPO, "third_party", "egoNPC")
PREP_DIR = os.path.join(EGONPC, "npc", "scripts", "data_prep", "party_host")
CALIB = os.path.join(PREP_DIR, "camera_info_cam1fit.yaml")


@pytest.fixture(scope="module")
def prep():
    pytest.importorskip("h5py")
    sys.path.insert(0, PREP_DIR)
    import party_host_prep
    return party_host_prep


@pytest.fixture(scope="module")
def calib():
    return pp.load_calib(CALIB)


def _scene(seed=0, h=270, w=480):
    """A textured RGB frame and a depth map with a gradient, holes and far pixels."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.stack([(xx * 255 // w), (yy * 255 // h), ((xx + yy) % 256)], -1).astype(np.uint8)
    rgb = np.clip(rgb.astype(int) + rng.integers(-20, 20, rgb.shape), 0, 255).astype(np.uint8)
    depth = (600 + 2 * yy + xx).astype(np.uint16)
    depth[rng.random((h, w)) < 0.15] = 0          # holes
    depth[:20] = 2500                               # beyond max_depth
    return rgb, depth


def test_load_calib_matches_prep(prep, calib):
    ref = prep.load_calib(CALIB)
    assert set(ref) == set(calib)
    for c in ref:
        for k in ("K", "d", "E"):
            np.testing.assert_array_equal(ref[c][k], calib[c][k])
        assert ref[c]["frame"] == calib[c]["frame"]
    assert calib["cam4"]["frame"] == "fr3_hand_tcp"


@pytest.mark.parametrize("cam,centre", [("cam1", False), ("cam3", False), ("cam4", True)])
def test_images_match_prep(prep, calib, tmp_path, cam, centre):
    import cv2

    rgb, depth = _scene(seed=hash(cam) % 1000)
    png, npy = tmp_path / "f.png", tmp_path / "f.npy"
    cv2.imwrite(str(png), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))   # the recorder wrote BGR PNGs
    np.save(npy, depth)

    ref_cam = prep.Cam(calib[cam], 1.5, centre=centre)
    ours = pp.CameraPrep(calib[cam], 1.5, centre=centre)
    np.testing.assert_allclose(ours.K, ref_cam.K)

    # The dataset's decode: JPEG -> BGR -> RGB -> CHW / 255.
    jpg = ref_cam.rgb_jpg(str(png))
    im = cv2.cvtColor(cv2.imdecode(jpg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    ref_rgb = np.moveaxis(im, -1, 0).astype(np.float32) / 255.0
    np.testing.assert_array_equal(ours.rgb(rgb), ref_rgb)

    ref_depth = ref_cam.depth(str(npy))
    np.testing.assert_array_equal(ours.depth_mm(depth), ref_depth)
    # rh20t_dataset: side_depth / 1000. in float64, then cast to float32.
    np.testing.assert_allclose(ours.depth(depth), (ref_depth / 1000.0).astype(np.float32),
                               rtol=0, atol=1e-7)
    assert ours.depth(depth).max() <= 1.5


def test_wrong_resolution_is_refused(calib):
    ours = pp.CameraPrep(calib["cam3"])
    with pytest.raises(ValueError, match="480x270"):
        ours.rgb(np.zeros((480, 848, 3), np.uint8))


def test_table_height_matches_prep(prep, calib):
    rgb, depth = _scene(1)
    Ks, Ds, Es = [], [], []
    for cam in ("cam1", "cam3"):
        c = pp.CameraPrep(calib[cam])
        Ks.append(c.K)
        Ds.append(c.depth_mm(depth))
        Es.append(calib[cam]["E"])
    assert pp.table_height(Ds, Ks, Es) == prep.table_height(Ds, Ks, Es)


def test_cam4_pose_matches_prep_and_round_trips(calib):
    rng = np.random.default_rng(3)
    E4 = calib["cam4"]["E"]
    for _ in range(20):
        pos = rng.uniform([0.3, -0.3, 0.1], [0.7, 0.3, 0.5])
        quat = Rotation.random(random_state=rng.integers(1 << 30)).as_quat()
        tz = rng.uniform(-0.03, 0.03)
        T = pp.cam4_W_from_tcp(pos, quat, E4, tz)
        # party_host_prep: T_cam = T_tcp @ E['cam4'], eef_pos = T_cam[:3, 3] + (0, 0, -table_z)
        T_tcp = np.eye(4)
        T_tcp[:3, :3] = Rotation.from_quat(quat).as_matrix()
        T_tcp[:3, 3] = pos
        ref = T_tcp @ E4
        np.testing.assert_allclose(T[:3, 3], ref[:3, 3] + [0, 0, -tz], atol=1e-12)
        np.testing.assert_allclose(T[:3, :3], ref[:3, :3], atol=1e-12)
        back = pp.tcp_base_from_cam4_W(T, E4, tz)
        np.testing.assert_allclose(back, T_tcp, atol=1e-9)


def test_rot6d_matches_dataset_and_pytorch3d():
    torch = pytest.importorskip("torch")
    p3d = pytest.importorskip("pytorch3d.transforms")
    sys.path.insert(0, EGONPC)
    from npc.dataset.rh20t_dataset import _rot6d

    q = Rotation.random(16, random_state=0).as_quat()
    R = Rotation.from_quat(q).as_matrix()
    np.testing.assert_allclose(pp.R_to_rot6d(R), _rot6d(q), atol=1e-6)
    np.testing.assert_allclose(pp.rot6d_to_R(pp.R_to_rot6d(R)), R, atol=1e-12)

    noisy = pp.R_to_rot6d(R) + np.random.default_rng(1).normal(0, 0.05, (16, 6))
    ref = p3d.rotation_6d_to_matrix(torch.from_numpy(noisy)).numpy()
    np.testing.assert_allclose(pp.rot6d_to_R(noisy), ref, atol=1e-9)


def test_gripper_conventions():
    # Training: grasp (1 = closed) -> grip = 1 - grasp -> gripper_cmd = 1 - 2 * grip.
    for grasp in (0.0, 1.0):
        dataset_cmd = 1 - 2 * (1 - grasp)
        crisp = 1.0 - grasp                     # crisp 1 = open
        assert pp.policy_grip_from_crisp(crisp) == dataset_cmd
    assert pp.crisp_from_policy_grip(+1.0) == 0.0   # close
    assert pp.crisp_from_policy_grip(-1.0) == 1.0   # open
    assert pp.crisp_from_policy_grip(0.3) == 0.0


def test_wrist_fov_override_crops_to_the_requested_lens():
    """wrist_camera.fov_deg (a checkpoint with another wrist lens, e.g. DROID): K of the 224 image has that field of view."""
    calib = pp.load_calib()
    c = pp.CameraPrep(calib["cam4"], centre=True, fov_deg=(82.3, 52.4))
    assert np.isclose(np.degrees(2 * np.arctan(112 / c.K[0, 0])), 82.3, atol=1e-6)
    assert np.isclose(np.degrees(2 * np.arctan(112 / c.K[1, 1])), 52.4, atol=1e-6)
    assert c.rgb(np.zeros((270, 480, 3), np.uint8)).shape == (3, 224, 224)
    with pytest.raises(ValueError, match="wider"):
        pp.CameraPrep(calib["cam4"], centre=True, fov_deg=(120.0, 52.4))
