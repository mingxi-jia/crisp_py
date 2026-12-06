"""Side-camera depth from the IR pairs with Fast-FoundationStereo, as the pod_insertion prep made it.

The pod policies (config/pod_n38_*.yaml) never saw the D455's own depth. Their
training depth is FFS on the left / right IR pair (emitter off), registered to
the colour camera, and both colour and depth were shrunk from the recorder's
848x480 to the calibration's 480x270. This module does the same to live frames
and hands deploy_sphere a RobotObs that looks like the one the sensor-depth
policies get (480x270 colour + uint16 mm depth per side camera), so everything
after it -- CameraPrep, table_z, the geometry check, the drawings -- is shared.

Mirrors, in third_party/egoNPC_pod/npc/scripts/data_prep/pod/:

    pod_hands_ffs.py   load_ffs / disparity (4 iterations, max_disp 416, the
                       triton cost volume), register (lift every IR pixel, move
                       it to the colour camera, project with the colour
                       distortion, z-buffer over a 2 x 2 splat)
    pod_to_duo.py      small: 848x480 -> 480x272 -> rows 1..270

register() here is that function verbatim (numpy); register_gpu() is the same
arithmetic in torch for the control loop. deploy/sphere/test_ffs_depth.py
checks one against the other and both against a training episode.

Torch is imported only when FfsDepth is built: the sensor-depth policies do not
load this module at all.
"""

import dataclasses
import os
import sys

import numpy as np

SRC_SIZE = (848, 480)          # width, height the recorder streamed
SMALL_SIZE = (480, 270)        # width, height of the calibration and of everything downstream
FFS_REPO = os.path.expanduser("~/patton_ws/code/Fast-FoundationStereo")
FFS_CKPT = "weights/20-30-48/model_best_bp2_serialize.pth"   # relative to the repo


def small(im: np.ndarray, nearest: bool = False) -> np.ndarray:
    """848x480 -> 480x270 as pod_to_duo.small: resize to 480x272, keep rows 1..270.

    Colour takes INTER_AREA, depth nearest. An image that is already 480x270 is
    returned unchanged, so a camera streamed at the small size passes through.
    """
    import cv2

    h, w = im.shape[:2]
    if (w, h) == SMALL_SIZE:
        return im
    if (w, h) != SRC_SIZE:
        raise ValueError(f"frame is {w}x{h}; expected {SRC_SIZE[0]}x{SRC_SIZE[1]} "
                         f"(or {SMALL_SIZE[0]}x{SMALL_SIZE[1]})")
    out = cv2.resize(im, (480, 272), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
    return np.ascontiguousarray(out[1:271])


@dataclasses.dataclass
class StereoCalib:
    """One camera's factory stereo calibration (the recorder's device_calibration.json)."""

    K_ir: np.ndarray           # left IR intrinsics at the streamed size
    baseline: float            # [m]
    R_ir2col: np.ndarray       # p_colour = R p_ir + t
    t_ir2col: np.ndarray
    K_col: np.ndarray
    dist_col: np.ndarray       # 5 coefficients, used as plumb_bob (as the prep did)

    @classmethod
    def from_device_json(cls, d: dict) -> "StereoCalib":
        K = lambda x: np.array([[x["fx"], 0, x["ppx"]], [0, x["fy"], x["ppy"]], [0, 0, 1]], np.float64)
        return cls(K(d["ir_left"]), float(d["stereo_baseline_m"]),
                   np.array(d["ir_left_to_color"]["R"], np.float64),
                   np.array(d["ir_left_to_color"]["t"], np.float64),
                   K(d["color"]), np.array(d["color"]["coeffs"], np.float64))

    @classmethod
    def from_stereo_npz(cls, arrays, name: str) -> "StereoCalib":
        g = lambda k: np.asarray(arrays[f"{name}/{k}"], np.float64)
        return cls(g("K_ir"), float(g("baseline")), g("R_ir2col"), g("t_ir2col"),
                   g("K_col"), g("dist_col").ravel()[:5])


def register(disp, Ki, B, R, t, Kc, dist, shape) -> np.ndarray:
    """pod_hands_ffs.register, verbatim: left-IR disparity -> depth in the colour image (uint16 mm, 0 = none)."""
    import cv2

    H, W = shape
    ok = disp > 0.5
    v, u = np.nonzero(ok)
    z = Ki[0, 0] * B / disp[ok]
    keep = (z > 0.1) & (z < 4.0)
    u, v, z = u[keep], v[keep], z[keep]
    P = np.stack([(u - Ki[0, 2]) * z / Ki[0, 0], (v - Ki[1, 2]) * z / Ki[1, 1], z], 1) @ R.T + t
    P = P[P[:, 2] > 0.05]
    uv = cv2.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), Kc, dist)[0].reshape(-1, 2)
    out = np.full(H * W, np.inf, np.float32)
    u0, v0 = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
    for du in (0, 1):
        for dv in (0, 1):
            uu, vv = u0 + du, v0 + dv
            m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            np.minimum.at(out, vv[m] * W + uu[m], P[m, 2].astype(np.float32))
    out[~np.isfinite(out)] = 0
    return np.clip(np.rint(out.reshape(H, W) * 1000), 0, 65535).astype(np.uint16)


def register_gpu(disp, cal: StereoCalib, shape) -> np.ndarray:
    """register() in torch (float64, so it rounds to the same millimetres). disp: (H, W) tensor on the GPU."""
    import torch

    H, W = shape
    dev = disp.device
    f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=dev)
    Ki, Kc, R, t = cal.K_ir, cal.K_col, f(cal.R_ir2col), f(cal.t_ir2col)
    d = disp.double()
    v, u = torch.nonzero(d > 0.5, as_tuple=True)
    z = Ki[0, 0] * cal.baseline / d[v, u]
    keep = (z > 0.1) & (z < 4.0)
    u, v, z = u[keep].double(), v[keep].double(), z[keep]
    P = torch.stack([(u - Ki[0, 2]) * z / Ki[0, 0], (v - Ki[1, 2]) * z / Ki[1, 1], z], 1) @ R.T + t
    P = P[P[:, 2] > 0.05]
    # cv2.projectPoints with (k1, k2, p1, p2, k3)
    x, y = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
    k1, k2, p1, p2, k3 = (float(c) for c in cal.dist_col[:5])
    r2 = x * x + y * y
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    u0 = torch.floor(Kc[0, 0] * xd + Kc[0, 2]).long()
    v0 = torch.floor(Kc[1, 1] * yd + Kc[1, 2]).long()
    zf = P[:, 2].float()
    out = torch.full((H * W,), float("inf"), dtype=torch.float32, device=dev)
    for du in (0, 1):
        for dv in (0, 1):
            uu, vv = u0 + du, v0 + dv
            m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            out.scatter_reduce_(0, vv[m] * W + uu[m], zf[m], reduce="amin")
    out[~torch.isfinite(out)] = 0
    mm = torch.clamp(torch.round(out.double() * 1000), 0, 65535)
    return mm.reshape(H, W).cpu().numpy().astype(np.uint16)


class FfsDepth:
    """The FFS model, set up as pod_hands_ffs.load_ffs / disparity."""

    def __init__(self, repo: str | None = None, ckpt: str | None = None,
                 valid_iters: int = 4, max_disp: int = 416):
        import torch

        repo = os.path.expanduser(repo or FFS_REPO)
        ckpt = os.path.expanduser(ckpt or FFS_CKPT)
        if not os.path.isabs(ckpt):
            ckpt = os.path.join(repo, ckpt)
        for p in (repo, ckpt):
            if not os.path.exists(p):
                raise FileNotFoundError(f"Fast-FoundationStereo: {p} not found (the config's ffs.repo / ffs.ckpt)")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        torch.backends.cudnn.benchmark = True
        self.torch = torch
        self.model = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.model.args.valid_iters, self.model.args.max_disp = valid_iters, max_disp
        self.model = self.model.cuda().eval()
        self.repo, self.ckpt, self.iters = repo, ckpt, valid_iters

    def disparity(self, left: np.ndarray, right: np.ndarray):
        """One IR pair, (H, W) Y8 or (H, W, 3) -> (H, W) float32 disparity in left-IR pixels, on the GPU."""
        torch = self.torch
        from core.utils.utils import InputPadder
        from Utils import AMP_DTYPE

        def t(im):
            im = np.asarray(im)
            if im.ndim == 2:
                im = np.repeat(im[..., None], 3, axis=2)
            return torch.from_numpy(np.ascontiguousarray(im)).cuda().float()[None].permute(0, 3, 1, 2)

        L, R = t(left), t(right)
        padder = InputPadder(L.shape, divis_by=32, force_square=False)
        L, R = padder.pad(L, R)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=True, dtype=AMP_DTYPE):
            d = self.model.forward(L, R, iters=self.iters, test_mode=True, optimize_build_volume="triton")
        return padder.unpad(d.float())[0, 0].clamp(min=0)

    def depth(self, left, right, cal: StereoCalib, color_shape=None) -> np.ndarray:
        """IR pair -> uint16 mm depth in the colour image at the streamed size."""
        shape = tuple(color_shape) if color_shape is not None else np.asarray(left).shape[:2]
        return register_gpu(self.disparity(left, right), cal, shape)


class FfsObsSource:
    """get_obs() for a policy whose side depth is FFS: robot state + frames, with
    each side camera's colour shrunk to 480x270 and its depth made here.

    Colour and the IR pair of a camera come from one frameset (GET /frames).
    Cameras missing from the reply (stale) are simply absent from the obs, which
    the policy reports as a StaleCameraError.
    """

    def __init__(self, robot, conf: dict):
        self.robot = robot
        self.side = [c["name"] for c in conf["side_cameras"]]
        self.wrist = conf["wrist_camera"]["name"]
        f = conf.get("ffs") or {}
        self.ffs = FfsDepth(f.get("repo"), f.get("ckpt"), int(f.get("valid_iters", 4)), int(f.get("max_disp", 416)))
        self.calib = self._stereo_calib()
        self.last_ms = {}

    def _stereo_calib(self) -> dict:
        import io

        r = self.robot._session.get(f"{self.robot.url}/stereo", timeout=self.robot.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"GET /stereo failed ({r.status_code}): {r.text[:300]}")
        z = np.load(io.BytesIO(r.content), allow_pickle=False)
        served = [str(c) for c in z["cameras"]]
        missing = [n for n in self.side if n not in served]
        if missing:
            raise RuntimeError(f"the robot server streams no IR pair for {missing} (it has {served}). "
                               f"These cameras need `ir: true` in its cameras config.")
        return {n: StereoCalib.from_stereo_npz(z, n) for n in self.side}

    def get_obs(self):
        import time

        from control.robot_client import CameraFrame, RobotObs

        t0 = time.perf_counter()
        state = self.robot.get_state()
        want = self.side + [self.wrist]
        frames = self.robot.get_frames(cams=want, ir=self.side)
        t1 = time.perf_counter()
        now = time.time()
        cams = {}
        for n in want:
            fr = frames.get(n)
            if fr is None:
                continue
            depth = None
            if n in self.side:
                if fr["ir_left"] is None:
                    continue
                full = self.ffs.depth(fr["ir_left"], fr["ir_right"], self.calib[n], fr["rgb"].shape[:2])
                depth = small(full, nearest=True)
            cams[n] = CameraFrame(rgb=small(fr["rgb"]), depth=depth, age_s=max(0.0, now - fr["stamp"]))
        self.last_ms = {"fetch": (t1 - t0) * 1e3, "ffs": (time.perf_counter() - t1) * 1e3}
        fields = {f.name: getattr(state, f.name) for f in dataclasses.fields(state)}
        return RobotObs(**fields, cameras=cams, camera_names=list(cams), inhand_camera=self.wrist)
