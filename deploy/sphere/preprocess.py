"""Observation preprocessing and geometry for the egoNPC sphere policy.

Pure numpy / OpenCV / scipy -- no torch -- so the robot-side loop stays light.
Everything here mirrors one specific piece of the training pipeline, and
deploy/sphere/test_preprocess.py checks each against the original:

    party_host_prep.py   Cam (undistort + squeeze to 224, K of the squeezed
                         image), table_height, the cam4-pose composition
    rh20t_dataset.py     JPEG decode, BGR->RGB, /255, depth /1000, gripper_cmd
    base_flow_policy.py  the 10-D action layout (pos, rot6d rows, grip)

(paths under third_party/egoNPC/npc/.)

Frames
------
base    the robot base, where RobotState.ee_position (fr3_hand_tcp) lives.
W       the policy's world: base moved straight down by table_z, no rotation.
cam4    the wrist camera, OpenCV axes. The policy's "eef" IS this camera: its
        proprio and its actions are cam4 poses in W, never the TCP.

    T_W_cam4  = shift(-table_z) @ T_base_tcp @ T_tcp_cam4
    T_base_tcp = shift(+table_z) @ T_W_cam4 @ inv(T_tcp_cam4)

Gripper
-------
crisp:  1.0 = open, 0.0 = closed (RobotClient.set_gripper).
policy: +1 = closed, -1 = open, both in its gripper_cmd input and in its
        action's last channel. Training derived it from the recorder's
        commanded grasp (1 = closed) as 1 - 2*(1 - grasp).
"""

import os

import numpy as np
from scipy.spatial.transform import Rotation

SIZE = 224                     # every image the policy sees is SIZE x SIZE
JPEG_QUALITY = 90              # the shard stored images as JPEG q90
# The rig's one calibration file. Every policy reads it; there is no per-policy copy.
CAMERA_INFO = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           "config", "camera_info.yaml")
CALIB_SIZE = (480, 270)        # (width, height) every sphere-family image is at before the 224 squeeze


# ---------------------------------------------------------------- calibration
def make_T(t, q_xyzw) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat(np.asarray(q_xyzw, float)).as_matrix()
    M[:3, 3] = np.asarray(t, float)
    return M


def load_calib(path=CAMERA_INFO, size=CALIB_SIZE) -> dict:
    """camera_info yaml -> {name: {K, d, w, h, E, frame}}, as party_host_prep.load_calib.

    K is the camera's intrinsics for `size` = (width, height), looked up
    exactly (never rescaled); a camera with no K at that size is an error.
    Reads both the per-size format of config/camera_info.yaml and the older
    single-K one (episode meta files, the egoNPC prep calibrations).

    E is camera -> `frame` (the robot base for the side cameras, fr3_hand_tcp
    for cam4), OpenCV camera axes, from t and q (x, y, z, w).
    """
    import yaml

    from control.projection import parse_intrinsics, size_key

    size = (int(size[0]), int(size[1]))
    with open(path) as f:
        C = yaml.safe_load(f)
    out = {}
    for c, v in C.items():
        if not isinstance(v, dict) or "k" not in v:
            continue
        ks = parse_intrinsics(v, c)
        if size not in ks:
            raise ValueError(f"{path}: {c} has no intrinsics for {size_key(size)} "
                             f"(have: {', '.join(size_key(s) for s in sorted(ks))})")
        out[c] = dict(K=ks[size].copy(),
                      d=np.array(v["d"], float),
                      w=size[0], h=size[1],
                      E=make_T(v["t"], v["q"]),
                      frame=v.get("frame", "base"))
    return out


def calib_hash(path=CAMERA_INFO) -> str:
    """Short content hash, so client and server can tell they agree."""
    import hashlib

    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


# ---------------------------------------------------------------- images
class CameraPrep:
    """Undistort (plumb_bob) and squeeze one camera's frames to 224 x 224.

    A copy of party_host_prep.Cam, fed from the robot server instead of PNG
    files. Squeeze, not crop: a 480x270 frame becomes 224x224 with its aspect
    ratio changed, and K follows with diag(224/w, 224/h, 1).

    centre=True is the wrist camera: undistorted onto the same focal lengths
    with the principal point moved to the image centre. The policy has no
    wrist intrinsics input; its wrist lens is a fixed field of view
    (model/sphere.py WRIST_CAMS['party_host']), which only matches a centred
    principal point.

    fov_deg (horizontal, vertical), with centre=True: undistort onto a pinhole
    with exactly this field of view instead of the camera's own (a crop when it
    is narrower). For a checkpoint whose wrist lens is not this rig's, e.g. the
    DROID pretraining (WRIST_CAMS['droid']: 82.3 x 52.4 deg).
    """

    def __init__(self, calib: dict, max_depth_m: float = 1.5, centre: bool = False, fov_deg=None):
        import cv2

        self.calib = calib
        self.w, self.h = calib["w"], calib["h"]
        self.max_mm = max_depth_m * 1000.0
        K1 = calib["K"].copy()
        if centre:
            K1[0, 2], K1[1, 2] = (self.w - 1) / 2.0, (self.h - 1) / 2.0
        if fov_deg is not None:
            if not centre:
                raise ValueError("fov_deg needs centre=True (the wrist camera)")
            fx, fy = (0.5 * n / np.tan(np.radians(float(f)) / 2.0) for n, f in zip((self.w, self.h), fov_deg))
            if fx < K1[0, 0] * 0.999 or fy < K1[1, 1] * 0.999:
                raise ValueError(f"fov_deg {list(fov_deg)} is wider than this camera sees "
                                 f"({np.degrees(2 * np.arctan(0.5 * self.w / K1[0, 0])):.1f} x "
                                 f"{np.degrees(2 * np.arctan(0.5 * self.h / K1[1, 1])):.1f} deg)")
            K1[0, 0], K1[1, 1] = fx, fy
        self.m1, self.m2 = cv2.initUndistortRectifyMap(
            calib["K"], calib["d"], None, K1, (self.w, self.h), cv2.CV_32FC1)
        self.K = np.diag([SIZE / self.w, SIZE / self.h, 1.0]) @ K1

    def _check(self, img, what):
        if img is None:
            raise ValueError(f"no {what} frame")
        if img.shape[:2] != (self.h, self.w):
            raise ValueError(
                f"{what} frame is {img.shape[1]}x{img.shape[0]}, but the calibration "
                f"(and the training data) is {self.w}x{self.h}. Shrink 848x480 frames "
                f"with deploy.sphere.ffs_depth.small first.")

    def rgb(self, rgb: np.ndarray, jpeg: bool = True) -> np.ndarray:
        """uint8 HxWx3 RGB -> float32 3x224x224 RGB in [0, 1].

        jpeg=True round-trips through JPEG q90 as the shard did, so the policy
        gets the same compression artefacts it was trained on. The prep worked
        in BGR (cv2.imread); converting first keeps the encoder's chroma
        handling identical.
        """
        import cv2

        self._check(rgb, "colour")
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        im = cv2.remap(bgr, self.m1, self.m2, cv2.INTER_LINEAR)
        im = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        if jpeg:
            ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise RuntimeError("JPEG encode failed")
            im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(np.moveaxis(im, -1, 0), dtype=np.float32) / 255.0

    def depth_mm(self, depth: np.ndarray) -> np.ndarray:
        """uint16 HxW millimetres -> uint16 224x224 millimetres, as stored in the shard.

        Nearest-neighbour throughout (depth must not be blended across edges);
        z beyond max_depth_m is set to 0, which the policy treats as invalid.
        """
        import cv2

        self._check(depth, "depth")
        d = np.asarray(depth).astype(np.float32)
        d = cv2.remap(d, self.m1, self.m2, cv2.INTER_NEAREST)
        d[d > self.max_mm] = 0
        return cv2.resize(d, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST).astype(np.uint16)

    def depth(self, depth: np.ndarray) -> np.ndarray:
        """uint16 HxW millimetres -> float32 224x224 metres (the dataset's /1000)."""
        return self.depth_mm(depth).astype(np.float32) / 1000.0


# ---------------------------------------------------------------- table
def table_height(depths_mm, Ks, Es) -> float:
    """Densest 1 cm height bin of the side cameras' points within 1.2 m of the base.

    party_host_prep.table_height verbatim: depths are the 224x224 uint16 mm
    images, Ks their 224 intrinsics, Es camera -> base. NaN when there are too
    few points.
    """
    zs = []
    vv, uu = np.mgrid[0:SIZE:2, 0:SIZE:2]
    for d, K, E in zip(depths_mm, Ks, Es):
        z = d[vv, uu].astype(np.float32) / 1000.0
        m = z > 0.1
        ray = np.stack([(uu[m] + 0.5 - K[0, 2]) / K[0, 0],
                        (vv[m] + 0.5 - K[1, 2]) / K[1, 1],
                        np.ones(m.sum())], -1)
        p = (ray * z[m][:, None]) @ E[:3, :3].T + E[:3, 3]
        keep = (np.hypot(p[:, 0], p[:, 1]) < 1.2) & (p[:, 2] > -1.0) & (p[:, 2] < 0.5)
        zs.append(p[keep, 2])
    z = np.concatenate(zs) if zs else np.zeros(0)
    if len(z) < 100:
        return float("nan")
    h, e = np.histogram(z, bins=np.arange(-1.0, 0.5001, 0.01))
    return float(e[np.argmax(h)] + 0.005)


def shift_T(table_z: float) -> np.ndarray:
    """base -> W: translate by (0, 0, -table_z)."""
    S = np.eye(4)
    S[2, 3] = -float(table_z)
    return S


# ---------------------------------------------------------------- poses
def pose_to_T(pos, quat_xyzw) -> np.ndarray:
    return make_T(pos, quat_xyzw)


def T_to_pose(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """4x4 -> (position, quaternion x y z w)."""
    return T[:3, 3].copy(), Rotation.from_matrix(T[:3, :3]).as_quat()


def cam4_W_from_tcp(tcp_pos, tcp_quat_xyzw, T_tcp_cam4, table_z) -> np.ndarray:
    """The policy's eef: T_W_cam4 = shift @ T_base_tcp @ T_tcp_cam4."""
    return shift_T(table_z) @ pose_to_T(tcp_pos, tcp_quat_xyzw) @ T_tcp_cam4


def tcp_base_from_cam4_W(T_W_cam4, T_tcp_cam4, table_z) -> np.ndarray:
    """Back to the robot: T_base_tcp = inv(shift) @ T_W_cam4 @ inv(T_tcp_cam4)."""
    return np.linalg.inv(shift_T(table_z)) @ T_W_cam4 @ np.linalg.inv(T_tcp_cam4)


def R_to_rot6d(R: np.ndarray) -> np.ndarray:
    """First two ROWS of R (rh20t_dataset._rot6d, pytorch3d matrix_to_rotation_6d)."""
    R = np.asarray(R, float)
    return np.concatenate([R[..., 0, :], R[..., 1, :]], -1)


def rot6d_to_R(r6: np.ndarray) -> np.ndarray:
    """pytorch3d rotation_6d_to_matrix: Gram-Schmidt on the two rows, third = cross."""
    r6 = np.asarray(r6, float)
    a1, a2 = r6[..., :3], r6[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, -1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], -2)


def action_to_T(a10: np.ndarray) -> np.ndarray:
    """One 10-D action (pos, rot6d, grip) -> 4x4 cam4 pose in W."""
    T = np.eye(4)
    T[:3, :3] = rot6d_to_R(a10[3:9])
    T[:3, 3] = a10[:3]
    return T


# ---------------------------------------------------------------- gripper
def policy_grip_from_crisp(crisp_value: float) -> float:
    """crisp (1 open, 0 closed) -> policy (+1 closed, -1 open)."""
    v = float(np.clip(crisp_value, 0.0, 1.0))
    return 1.0 - 2.0 * v


def crisp_from_policy_grip(g: float) -> float:
    """Policy action channel (>0 close) -> crisp command, binarised.

    Training labels were exactly +-1, so the sign is the decision.
    """
    return 0.0 if float(g) > 0.0 else 1.0
