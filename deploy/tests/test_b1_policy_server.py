"""The B1 (DP3 + in-hand) server's request -> observation conversion (no checkpoint needed)."""
import numpy as np

from deploy import b1_policy_server as b1
from deploy import sphere_policy_server as srv


def test_cloud_is_the_valid_cameras_depth_in_W_cropped_to_the_box():
    req = srv.validate_request(srv.dummy_request(n_side=3), 3)       # cameras at (0.5, 0, 0.8) looking down, depth 0.8
    P, C = b1.cloud_from_request(req)
    assert len(P) > 1000 and C.shape == P.shape
    assert np.allclose(P[:, 2], 0.0, atol=1e-5)                       # the table plane z = 0 in W
    lo, hi = np.array(b1.BBOX[0::2]), np.array(b1.BBOX[1::2])
    assert np.all(P >= lo - 1e-6) and np.all(P <= hi + 1e-6)
    assert C.min() >= 0.0 and C.max() <= 1.0
    # pixel (u, v) of camera 0 back-projects with the +0.5 pixel centre, as real_shard_to_b1.cloud
    K, E = req["side_K"][0], req["side_E"][0]
    x = np.array([(112 + 0.5 - K[0, 2]) * 0.8 / K[0, 0], (112 + 0.5 - K[1, 2]) * 0.8 / K[1, 1], 0.8]) @ E[:3, :3].T + E[:3, 3]
    assert np.abs(P - x).sum(1).min() < 1e-5
    one = dict(req, side_valid=np.array([1, 0, 0], np.float32))
    assert len(b1.cloud_from_request(one)[0]) * 3 == len(P)           # masked cameras contribute nothing
    none = dict(req, side_valid=np.zeros(3, np.float32))
    assert len(b1.cloud_from_request(none)[0]) == 0


def test_wrist_image_is_resized_through_uint8():
    w = np.random.default_rng(0).random((3, 224, 224), dtype=np.float32)
    out = b1.wrist128(w, 128)
    assert out.shape == (3, 128, 128) and out.dtype == np.float32
    assert np.allclose(out * 255, np.rint(out * 255), atol=1e-4)      # uint8 levels, as the training file stores
