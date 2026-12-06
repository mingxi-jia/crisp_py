"""Live Fast-FoundationStereo (FFS) depth from the three static D455s, fused
into one coloured point cloud in the robot base frame and shown in Open3D.

    conda activate ros_env
    python scripts/live_ffs_pcd.py                       # cam1 + cam2 + cam3
    python scripts/live_ffs_pcd.py --cams cam1 cam3 --valid-iters 8 --zfar 1.5
    python scripts/live_ffs_pcd.py --res 1280x800 --fps 15 --2d   # full-res IR
    python scripts/live_ffs_pcd.py --res 1280x800 --color-res 640x480
    python scripts/live_ffs_pcd.py --list-res                     # modes the cameras offer

Resolution (D455, IR y8 and colour rgb8; --list-res asks the devices):

    1280x800   IR 15/30      colour up to 30     full sensor
    1280x720   IR 5/15/30    colour up to 30
     848x480   IR up to 90   colour up to 60     default
     640x480   IR up to 90   colour up to 60
     640x360 / 480x270 / 424x240   IR + colour up to 90

--res sets the IR size FFS runs on (and the colour size unless --color-res is
given; colour only paints the points, so it can differ). FFS time on the 4090,
3 cameras batched, 4 iters: ~64 ms at 848x480, ~165 ms at 1280x800. Higher
resolution means larger disparities: the nearest depth FFS can see is
fx * baseline / --max-disp, printed per camera at startup.

Per camera, every frame:

    IR left + IR right (y8, rectified by the device) --FFS--> disparity (IR-left px)
    depth = fx_ir * baseline / disparity
    IR-left points --(SDK extrinsics)--> colour optical frame --K_colour--> RGB per point
    colour frame --(--config, default config/camera_info.yaml: t, q)--> robot base frame

The IR pair is what FFS sees (the D455's stereo pair is the IR imagers, not
the RGB camera), so the RGB only paints the points. Points the colour camera
cannot see (outside its FOV) are dropped.

Viewer keys:  1 / 2 / 3  toggle each camera's points   (in --cams order)
              space      pause / resume updates
              Q / Esc    quit

--2d adds an OpenCV window, one row per camera: IR left | IR right | FFS
disparity (turbo, scaled per camera to its own 1st-99th percentile; the range
in px is printed on the tile, black = no valid match). Q in that window quits too.

Two ways to get frames:

  * direct (default): this script opens the cameras itself. The robot server
    (scripts/start_all.sh) and ROS camera nodes must not be holding them -- only
    one process may own a RealSense device.
  * --server URL: frames come from a running robot server's GET /stereo, so it
    runs alongside start_all.sh (config/cameras.yaml streams the IR pairs):

        ./scripts/start_all.sh
        python scripts/live_ffs_pcd.py --server http://localhost:7000 --2d

    Resolution, fps and emitter then come from config/cameras.yaml
    (--res / --fps / --no-emitter are ignored). --cams still names camera_info
    entries (cam3, not agentview); the server says which of its cameras is which.

  * direct with --cameras-config FILE: each camera opens exactly as that
    camera file says -- size, fps, emitter and the RGB / IR (ir_*) exposure
    and gain, applied by the pedal recorder's own code -- so this shows FFS on
    what a recording with that config gets:

        python scripts/live_ffs_pcd.py --cameras-config config/data_collection.yaml --2d

    Cameras are matched by serial (the config's agentview is cam3 here);
    --res / --color-res / --fps / --no-emitter are ignored.
"""

import argparse
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from control.projection import CameraCalibration  # noqa: E402

# Rig serials, as in control/launch_three_cameras.launch.py. The key is the
# config/camera_info.yaml entry holding the camera's pose in the base frame.
SERIALS = {
    "cam1": "234322306820",
    "cam2": "239222303414",
    "cam3": "239222303046",     # a.k.a. agentview
}
FFS_REPO = Path.home() / "patton_ws/code/Fast-FoundationStereo"
FFS_CKPT = FFS_REPO / "weights/20-30-48/model_best_bp2_serialize.pth"
COLORS = {"cam1": (1.0, 0.3, 0.3), "cam2": (0.3, 1.0, 0.3), "cam3": (0.3, 0.5, 1.0)}


# --------------------------------------------------------------------- camera
class CameraGeometry:
    """Disparity -> coloured base-frame cloud. Subclasses set K_ir, baseline,
    R_ir2col, t_ir2col, K_col, dist_col, col_size, R_base_col, t_base_col."""

    name: str
    K_ir: np.ndarray
    baseline: float
    R_ir2col: np.ndarray
    t_ir2col: np.ndarray
    K_col: np.ndarray
    dist_col: np.ndarray
    col_size: tuple
    R_base_col: np.ndarray
    t_base_col: np.ndarray

    def load_pose(self, config):
        calib = CameraCalibration.load(self.name, config)
        if calib is None:
            raise RuntimeError(f"{self.name}: no pose in {config or 'config/camera_info.yaml'}")
        self.R_base_col, self.t_base_col = calib.pose_in_base()

    # ---------------------------------------------------------- geometry
    def cloud(self, disp, rgb, scale, zmin, zfar, stride, bbox=None):
        """Disparity (IR-left, (H,W) torch tensor on the GPU, possibly downscaled)
        -> (N,3) base-frame points, (N,3) colours in [0,1], as numpy. All on the GPU:
        on the CPU this costs ~150 ms a camera at 848x480."""
        import torch

        dev = disp.device
        if not hasattr(self, "_g"):
            f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
            self._g = dict(R_ic=f(self.R_ir2col), t_ic=f(self.t_ir2col), R_bc=f(self.R_base_col),
                           t_bc=f(self.t_base_col))
        g = self._g
        K = self.K_ir.copy()
        K[:2] *= scale
        d = disp[::stride, ::stride]
        H, W = disp.shape
        vv, uu = torch.meshgrid(torch.arange(0, H, stride, device=dev, dtype=torch.float32),
                                torch.arange(0, W, stride, device=dev, dtype=torch.float32), indexing="ij")
        # Pixels whose match would fall off the right image's left edge have no
        # real correspondence; FFS still guesses there, so drop them.
        ok = (d > 0.5) & (uu - d >= 0)
        z = K[0, 0] * self.baseline / d.clamp(min=0.5)
        ok &= (z > zmin) & (z < zfar)
        u, v, z = uu[ok], vv[ok], z[ok]
        p_ir = torch.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)

        p_col = p_ir @ g["R_ic"].T + g["t_ic"]
        x, y = p_col[:, 0] / p_col[:, 2], p_col[:, 1] / p_col[:, 2]
        k1, k2, p1, p2, k3 = (float(c) for c in self.dist_col)
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        cu = torch.round(self.K_col[0, 0] * xd + self.K_col[0, 2]).long()
        cv = torch.round(self.K_col[1, 1] * yd + self.K_col[1, 2]).long()
        cw, ch = self.col_size
        keep = (cu >= 0) & (cu < cw) & (cv >= 0) & (cv < ch) & (p_col[:, 2] > 0)
        p_base = p_col @ g["R_bc"].T + g["t_bc"]
        if bbox is not None:
            lo = torch.tensor(bbox[0::2], device=dev, dtype=torch.float32)
            hi = torch.tensor(bbox[1::2], device=dev, dtype=torch.float32)
            keep &= ((p_base >= lo) & (p_base <= hi)).all(1)
        rgb_t = torch.from_numpy(rgb).to(dev)
        cols = rgb_t[cv[keep], cu[keep]].float() / 255.0
        return p_base[keep].double().cpu().numpy(), cols.double().cpu().numpy()


class StereoCamera(CameraGeometry):
    """One D455 opened directly: IR left/right + colour, latest frameset kept by a thread."""

    def __init__(self, name, serial, width, height, fps, emitter, config=None,
                 color_size=None, max_disp=None, cam_cfg=None):
        import pyrealsense2 as rs

        self.name, self.serial = name, serial
        cw, ch = color_size or (width, height)
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.infrared, 1, width, height, rs.format.y8, fps)
        cfg.enable_stream(rs.stream.infrared, 2, width, height, rs.format.y8, fps)
        cfg.enable_stream(rs.stream.color, cw, ch, rs.format.rgb8, fps)
        self.pipe = rs.pipeline()
        # A device released by a previous process sometimes still reports
        # "Device or resource busy" for a moment; retry rather than die.
        for attempt in range(5):
            try:
                profile = self.pipe.start(cfg)
                break
            except RuntimeError as e:
                if "busy" not in str(e).lower() or attempt == 4:
                    raise
                print(f"[{name}] {e} -- retrying")
                time.sleep(1.0)

        if cam_cfg is not None:
            # A cameras*.yaml entry: emitter + RGB / IR exposure and gain, set
            # exactly as record/pedal_record.py sets them.
            from record.pedal_record import apply_options
            apply_options(profile.get_device(), cam_cfg)
        else:
            depth_sensor = profile.get_device().first_depth_sensor()
            if depth_sensor.supports(rs.option.emitter_enabled):
                depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if emitter else 0.0)

        ir1 = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        ir2 = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        col = profile.get_stream(rs.stream.color).as_video_stream_profile()
        i, c = ir1.get_intrinsics(), col.get_intrinsics()
        self.K_ir = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]])
        self.K_col = np.array([[c.fx, 0, c.ppx], [0, c.fy, c.ppy], [0, 0, 1]])
        self.dist_col = np.array(list(c.coeffs)[:5], dtype=np.float64)
        self.col_size = (c.width, c.height)
        # IR1 -> IR2 translation: the stereo baseline (IR2 sits at -x).
        self.baseline = abs(ir1.get_extrinsics_to(ir2).translation[0])
        e = ir1.get_extrinsics_to(col)       # p_col = R p_ir + t, R column-major
        self.R_ir2col = np.asarray(e.rotation, dtype=np.float64).reshape(3, 3).T
        self.t_ir2col = np.asarray(e.translation, dtype=np.float64)

        self.load_pose(config)

        self.latest = None                   # (ir1, ir2, rgb, stamp)
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"rs-{name}")
        self.thread.start()
        near = f"  nearest {self.K_ir[0, 0] * self.baseline / max_disp:.2f} m" if max_disp else ""
        expo = ""
        if cam_cfg is not None:
            def one(a, us, g):
                return "auto" if (a or (a is None and us is None)) else f"{us / 1000:g} ms g{g}"
            ir_set = any(v is not None for v in (cam_cfg.ir_auto_exposure, cam_cfg.ir_exposure_us, cam_cfg.ir_gain))
            expo = (f"  RGB {one(cam_cfg.auto_exposure, cam_cfg.exposure_us, cam_cfg.gain)}"
                    f"  IR {one(cam_cfg.ir_auto_exposure, cam_cfg.ir_exposure_us, cam_cfg.ir_gain) if ir_set else 'as RGB'}")
        print(f"[{name}] {serial}  IR {width}x{height} colour {cw}x{ch} @{fps}  "
              f"baseline {self.baseline*1000:.1f} mm  fx {self.K_ir[0, 0]:.0f}{near}  "
              f"emitter {'on' if emitter else 'off'}{expo}")

    def _run(self):
        while not self.stop_evt.is_set():
            try:
                fs = self.pipe.wait_for_frames(2000)
            except RuntimeError as e:
                print(f"[{self.name}] {e}")
                continue
            f1, f2, fc = fs.get_infrared_frame(1), fs.get_infrared_frame(2), fs.get_color_frame()
            if not (f1 and f2 and fc):
                continue
            item = (np.asanyarray(f1.get_data()).copy(), np.asanyarray(f2.get_data()).copy(),
                    np.asanyarray(fc.get_data()).copy(), time.time())
            with self.lock:
                self.latest = item

    def get(self):
        with self.lock:
            return self.latest

    def close(self):
        self.stop_evt.set()
        self.thread.join(timeout=3)
        try:
            self.pipe.stop()
        except Exception:
            pass

class ServerCamera(CameraGeometry):
    """One camera's frames as served by the robot server's /stereo; filled by ServerFeed."""

    def __init__(self, name, server_name, arrays, config):
        self.name, self.server_name = name, server_name
        g = lambda k: arrays[f"{server_name}/{k}"]
        self.K_ir, self.baseline = g("K_ir"), float(g("baseline"))
        self.K_col, self.dist_col = g("K_col"), g("dist_col")
        self.col_size = tuple(int(v) for v in g("col_size"))
        self.R_ir2col, self.t_ir2col = g("R_ir2col"), g("t_ir2col")
        self.load_pose(config)
        self.latest = None
        self.feed = None

    def set_frames(self, arrays):
        g = lambda k: arrays[f"{self.server_name}/{k}"]
        self.latest = (g("ir_left"), g("ir_right"), g("rgb"), float(g("stamp")))

    def get(self):
        return self.latest

    def close(self):
        if self.feed is not None:
            self.feed.close()


class ServerFeed:
    """Polls GET <url>/stereo for all wanted cameras in one request, in a thread."""

    def __init__(self, url, names, config, max_disp=None):
        import io
        import urllib.request

        self.url, self._io, self._req = url.rstrip("/"), io, urllib.request
        arrays = self._fetch(None)
        served = [str(c) for c in arrays["cameras"]]
        by_calib = {str(arrays[f"{c}/calibration"]): c for c in served}
        missing = [n for n in names if n not in by_calib]
        if missing:
            raise SystemExit(f"[ffs] server {self.url} has no IR frames for {missing}; it serves "
                             f"{ {k: v for k, v in by_calib.items()} } (calibration key: server name). "
                             f"Its cameras need `ir: true` in config/cameras.yaml")
        self.cams = [ServerCamera(n, by_calib[n], arrays, config) for n in names]
        self.query = ",".join(c.server_name for c in self.cams)
        for c in self.cams:
            c.set_frames(arrays)
            c.feed = self
            ir = arrays[f"{c.server_name}/ir_left"]
            near = f"  nearest {c.K_ir[0, 0] * c.baseline / max_disp:.2f} m" if max_disp else ""
            print(f"[{c.name}] from server as {c.server_name!r}  IR {ir.shape[1]}x{ir.shape[0]} "
                  f"colour {c.col_size[0]}x{c.col_size[1]}  baseline {c.baseline*1000:.1f} mm{near}")
        self.stop_evt = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="stereo-feed")
        self.thread.start()

    def _fetch(self, query):
        url = f"{self.url}/stereo" + (f"?cams={query}" if query else "")
        try:
            with self._req.urlopen(url, timeout=5) as r:
                data = r.read()
        except Exception as e:
            body = getattr(e, "read", lambda: b"")()
            raise RuntimeError(f"GET {url}: {e} {body[:300].decode(errors='replace')}") from None
        return np.load(self._io.BytesIO(data), allow_pickle=False)

    def _run(self):
        last, errors = None, 0
        while not self.stop_evt.is_set():
            try:
                arrays = self._fetch(self.query)
                errors = 0
            except RuntimeError as e:
                errors += 1
                if errors in (1, 10) or errors % 100 == 0:
                    print(f"[ffs] {e}")
                self.stop_evt.wait(0.5)
                continue
            if set(str(c) for c in arrays["cameras"]) != {c.server_name for c in self.cams}:
                self.stop_evt.wait(0.02)       # a camera was stale: wait for a full set
                continue
            stamps = tuple(float(arrays[f"{c.server_name}/stamp"]) for c in self.cams)
            if stamps != last:
                last = stamps
                for c in self.cams:
                    c.set_frames(arrays)
            self.stop_evt.wait(0.01)

    def close(self):
        self.stop_evt.set()
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=3)


# ------------------------------------------------------------------------ FFS
class FFS:
    def __init__(self, repo, ckpt, valid_iters, max_disp, build_volume):
        import torch

        sys.path.insert(0, str(repo))
        torch.backends.cudnn.benchmark = True
        torch.autograd.set_grad_enabled(False)
        from core.utils.utils import InputPadder  # noqa: F401  (FFS repo on path)
        from Utils import AMP_DTYPE

        self.torch, self.amp = torch, AMP_DTYPE
        self.model = torch.load(str(ckpt), map_location="cpu", weights_only=False).cuda().eval()
        self.model.args.valid_iters = valid_iters
        self.model.args.max_disp = max_disp
        self.iters, self.build_volume = valid_iters, build_volume

    def __call__(self, lefts, rights):
        """Lists of (H,W) uint8 IR images (same size) -> (B,H,W) float32 disparity, on the GPU."""
        torch = self.torch
        from core.utils.utils import InputPadder

        def t(imgs):
            x = torch.from_numpy(np.stack(imgs)).cuda().float()      # B,H,W
            return x[:, None].expand(-1, 3, -1, -1).contiguous()     # grey -> 3 ch
        L, R = t(lefts), t(rights)
        padder = InputPadder(L.shape, divis_by=32, force_square=False)
        L, R = padder.pad(L, R)
        # FFS's triton cost-volume kernel only takes batch 1, so with it the
        # cameras go through one at a time; pytorch1 takes the whole batch.
        chunks = [(L[i:i + 1], R[i:i + 1]) for i in range(len(L))] if self.build_volume == "triton" else [(L, R)]
        out = []
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=True, dtype=self.amp):
            for l, r in chunks:
                out.append(self.model.forward(l, r, iters=self.iters, test_mode=True,
                                              optimize_build_volume=self.build_volume))
        d = torch.cat(out)
        return padder.unpad(d.float())[:, 0].clamp(min=0)


def prep(im, scale):
    import cv2
    return im if scale == 1 else cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------- worker
class Worker:
    """Grabs the newest frames from every camera, runs FFS as one batch,
    publishes per-camera clouds for the viewer."""

    def __init__(self, cams, ffs, args):
        self.cams, self.ffs, self.args = cams, ffs, args
        self.result, self.seq, self.fps = {}, 0, 0.0
        self.panels = {}                     # name -> (ir_left, ir_right, disparity), for --2d
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="ffs")
        self.thread.start()

    def _run(self):
        import torch

        # Grad mode is per thread: the main thread's set_grad_enabled(False)
        # does not reach this one.
        with torch.inference_mode():
            self._loop()

    def _loop(self):
        a, last_stamp = self.args, {}
        t_prev, t_print = time.time(), time.time()
        while not self.stop_evt.is_set():
            # Always the whole set (a fixed batch keeps cudnn/triton on one shape),
            # once any camera has a frame not yet processed.
            frames = {c.name: c.get() for c in self.cams}
            if all(f[3] == last_stamp.get(n) for n, f in frames.items()):
                time.sleep(0.003)
                continue
            names = list(frames)
            t0 = time.time()
            disp = self.ffs([prep(frames[n][0], a.scale) for n in names],
                            [prep(frames[n][1], a.scale) for n in names])
            t1 = time.time()
            out = {}
            for i, cam in enumerate(self.cams):
                out[cam.name] = cam.cloud(disp[i], frames[cam.name][2], a.scale, a.zmin, a.zfar,
                                          a.stride, a.bbox)
                last_stamp[cam.name] = frames[cam.name][3]
            panels = ({cam.name: (frames[cam.name][0], frames[cam.name][1], disp[i].float().cpu().numpy())
                       for i, cam in enumerate(self.cams)} if a.two_d else {})
            t2 = time.time()
            with self.lock:
                self.result.update(out)
                self.panels = panels
                self.seq += 1
                dt = t2 - t_prev
                self.fps = 0.9 * self.fps + 0.1 / max(dt, 1e-6) if self.fps else 1 / max(dt, 1e-6)
            t_prev = t2
            if t2 - t_print > 2.0:
                t_print = t2
                n_pts = sum(len(p) for p, _ in out.values())
                print(f"[ffs] {self.fps:5.1f} Hz  ffs {1000*(t1-t0):5.1f} ms  cloud {1000*(t2-t1):5.1f} ms  "
                      f"batch {len(names)}  {n_pts/1e3:.0f}k pts")

    def get(self):
        with self.lock:
            return self.seq, dict(self.result)

    def get_panels(self):
        with self.lock:
            return self.seq, dict(self.panels)


    def stop(self):
        self.stop_evt.set()
        self.thread.join(timeout=5)


def mosaic(panels, names, max_width=1800):
    """One row per camera: IR left | IR right | disparity, with labels."""
    import cv2

    rows = []
    for n in names:
        if n not in panels:
            continue
        l, r, d = panels[n]
        H, W = l.shape
        if d.shape != (H, W):                # --scale: FFS ran on a resized pair
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST) * (W / d.shape[1])
        ok = d > 0.5
        lo, hi = (np.percentile(d[ok], [1, 99]) if ok.any() else (0.0, 1.0))
        norm = np.clip((d - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        dc = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        dc[~ok] = 0
        tiles = [cv2.cvtColor(l, cv2.COLOR_GRAY2BGR), cv2.cvtColor(r, cv2.COLOR_GRAY2BGR), dc]
        labels = [f"{n}  IR left", f"{n}  IR right", f"{n}  disparity {lo:.0f}-{hi:.0f} px"]
        for t, txt in zip(tiles, labels):
            cv2.putText(t, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(t, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(np.concatenate(tiles, 1))
    if not rows:
        return None
    img = np.concatenate(rows, 0)
    if img.shape[1] > max_width:
        f = max_width / img.shape[1]
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return img


# --------------------------------------------------------------------- viewer
def view(worker, names, args):
    import open3d as o3d

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window("live FFS  |  1/2/3 toggle cameras, space pause, Q quit", 1600, 1000)
    opt = vis.get_render_option()
    opt.point_size = args.point_size
    opt.background_color = np.array([0.08, 0.08, 0.08])

    shown = {n: True for n in names}
    state = {"paused": False, "quit": False}
    clouds = {n: o3d.geometry.PointCloud() for n in names}
    vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(0.2))
    for c in clouds.values():
        vis.add_geometry(c)
    # Small frame at each camera so a misplaced cloud can be traced to its camera.
    for cam in worker.cams:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = cam.R_base_col, cam.t_base_col
        vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(0.08).transform(T))

    def toggle(i):
        def cb(_):
            if i < len(names):
                n = names[i]
                shown[n] = not shown[n]
                print(f"[view] {n} {'on' if shown[n] else 'off'}")
                state["dirty"] = True
            return False
        return cb
    for i in range(min(len(names), 9)):
        vis.register_key_callback(ord(str(i + 1)), toggle(i))

    def pause(_):
        state["paused"] = not state["paused"]
        print(f"[view] {'paused' if state['paused'] else 'live'}")
        return False
    vis.register_key_callback(ord(" "), pause)

    def quit_(_):
        state["quit"] = True
        return False
    vis.register_key_callback(ord("Q"), quit_)

    ctr = vis.get_view_control()
    ctr.set_lookat([0.55, 0.0, 0.15])
    ctr.set_front([-1.0, 0.0, 0.8])
    ctr.set_up([0.0, 0.0, 1.0])
    ctr.set_zoom(0.5)

    seen, data, seen_2d = -1, {}, -1
    while not state["quit"]:
        if not vis.poll_events():
            break
        seq, res = worker.get()
        if (seq != seen and not state["paused"]) or state.pop("dirty", False):
            if seq != seen and not state["paused"]:
                data, seen = res, seq
            for n, pc in clouds.items():
                pts, cols = data.get(n, (np.zeros((0, 3)), np.zeros((0, 3))))
                if not shown[n]:
                    pts, cols = pts[:0], cols[:0]
                pc.points = o3d.utility.Vector3dVector(pts)
                if args.tint:
                    cols = 0.6 * cols + 0.4 * np.asarray(COLORS.get(n, (1, 1, 1)))
                pc.colors = o3d.utility.Vector3dVector(cols)
                vis.update_geometry(pc)
        vis.update_renderer()
        if args.two_d:
            import cv2
            seq2, panels = worker.get_panels()
            if seq2 != seen_2d and not state["paused"]:
                seen_2d = seq2
                img = mosaic(panels, names)
                if img is not None:
                    cv2.imshow("live FFS 2D  |  IR left / IR right / disparity", img)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                state["quit"] = True
        time.sleep(0.005)
    vis.destroy_window()
    if args.two_d:
        import cv2
        cv2.destroyAllWindows()


# ----------------------------------------------------------------- resolutions
def parse_res(s):
    try:
        w, h = (int(v) for v in s.lower().split("x"))
        return w, h
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, e.g. 1280x800, got {s!r}")


def device_modes(serial):
    """{(w, h): fps set} for IR-left y8 and colour rgb8 on one device, or None if absent."""
    import pyrealsense2 as rs

    for dev in rs.context().query_devices():
        if dev.get_info(rs.camera_info.serial_number) != serial:
            continue
        ir, col = {}, {}
        for s in dev.query_sensors():
            for p in s.get_stream_profiles():
                v = p.as_video_stream_profile()
                if p.stream_type() == rs.stream.infrared and p.format() == rs.format.y8 and p.stream_index() == 1:
                    ir.setdefault((v.width(), v.height()), set()).add(p.fps())
                elif p.stream_type() == rs.stream.color and p.format() == rs.format.rgb8:
                    col.setdefault((v.width(), v.height()), set()).add(p.fps())
        return ir, col
    return None


def list_res(names):
    for n in names:
        modes = device_modes(SERIALS[n])
        if modes is None:
            print(f"== {n} ({SERIALS[n]}): not connected")
            continue
        ir, col = modes
        print(f"== {n} ({SERIALS[n]})")
        print(f"   {'size':>9}  {'IR fps':<18} colour fps")
        for wh in sorted(set(ir) | set(col), key=lambda x: -x[0] * x[1]):
            fmt = lambda d: ",".join(map(str, sorted(d.get(wh, ())))) or "-"
            print(f"   {wh[0]:>4}x{wh[1]:<4}  {fmt(ir):<18} {fmt(col)}")


def check_modes(names, ir_size, col_size, fps):
    """Fail before opening anything if a camera cannot do the requested mode."""
    bad = []
    for n in names:
        modes = device_modes(SERIALS[n])
        if modes is None:
            bad.append(f"{n} ({SERIALS[n]}) not connected")
            continue
        ir, col = modes
        if fps not in ir.get(ir_size, ()):
            bad.append(f"{n}: IR {ir_size[0]}x{ir_size[1]}@{fps} not supported "
                       f"(fps there: {sorted(ir.get(ir_size, ())) or 'none'})")
        if fps not in col.get(col_size, ()):
            bad.append(f"{n}: colour {col_size[0]}x{col_size[1]}@{fps} not supported "
                       f"(fps there: {sorted(col.get(col_size, ())) or 'none'})")
    if bad:
        raise SystemExit("[ffs] " + "\n[ffs] ".join(bad) + "\n[ffs] see --list-res")


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", metavar="URL",
                    help="take frames from a running robot server (e.g. http://localhost:7000) "
                         "instead of opening the cameras; needs `ir: true` in config/cameras.yaml)")
    ap.add_argument("--config", type=Path, default=REPO / "config/camera_info.yaml",
                    help="camera_info yaml with each camera's base-frame pose (t, q)")
    ap.add_argument("--cameras-config", type=Path, metavar="FILE",
                    help="open the cameras as this camera file says (size, fps, emitter, RGB/IR "
                         "exposure+gain), e.g. config/data_collection.yaml; matched by serial")
    ap.add_argument("--cams", nargs="+", default=list(SERIALS), choices=list(SERIALS))
    ap.add_argument("--res", type=parse_res, metavar="WxH",
                    help="IR (and colour) size, e.g. 1280x800, 848x480, 640x480; overrides --width/--height")
    ap.add_argument("--color-res", type=parse_res, metavar="WxH",
                    help="colour size if different from --res (colour only paints the points)")
    ap.add_argument("--list-res", action="store_true", help="print the modes each camera supports and exit")
    ap.add_argument("--width", type=int, default=848)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30,
                    help="camera rate; FFS runs as fast as it can on the newest frames (1280x800 IR: 15 or 30)")
    ap.add_argument("--no-emitter", action="store_true",
                    help="turn the IR dot projectors off (they add texture for stereo; default on)")
    ap.add_argument("--ffs-repo", type=Path, default=FFS_REPO)
    ap.add_argument("--ckpt", type=Path, default=FFS_CKPT)
    ap.add_argument("--valid-iters", type=int, default=4, help="FFS refinement iterations (8 = slower, sharper)")
    ap.add_argument("--max-disp", type=int, default=192)
    ap.add_argument("--build-volume", default="pytorch1", choices=["pytorch1", "triton"],
                    help="FFS cost-volume build: pytorch1 batches the cameras (~65 ms for 3 at 848x480 on the 4090); "
                         "triton is batch-1 only (~74 ms)")
    ap.add_argument("--scale", type=float, default=1.0, help="resize IR before FFS (e.g. 0.5 for speed)")
    ap.add_argument("--zmin", type=float, default=0.15, help="metres, along the IR camera axis")
    ap.add_argument("--zfar", type=float, default=2.5)
    ap.add_argument("--stride", type=int, default=2,
                    help="use every Nth pixel for the cloud (1 = ~1.1M points for 3 cameras, heavy for Open3D)")
    ap.add_argument("--bbox", type=float, nargs=6, metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"),
                    help="keep only points inside this base-frame box (metres)")
    ap.add_argument("--point-size", type=float, default=2.0)
    ap.add_argument("--2d", dest="two_d", action="store_true",
                    help="also show IR left / IR right / FFS disparity per camera in an OpenCV window")
    ap.add_argument("--tint", action="store_true", help="tint each camera's points (red/green/blue) to see overlap")
    args = ap.parse_args()

    if args.list_res:
        if args.server:
            raise SystemExit("[ffs] --list-res asks the devices directly; it does not work with --server")
        list_res(args.cams)
        return
    if args.server:
        print(f"[ffs] frames from {args.server}/stereo (size, fps, emitter set by the server's cameras config)"
              + (f"  FFS input x{args.scale}" if args.scale != 1 else ""))
    elif args.cameras_config:
        from record.pedal_record import load_config
        by_serial = {c.serial: c for c in load_config(args.cameras_config)}
        missing = [n for n in args.cams if SERIALS[n] not in by_serial]
        if missing:
            raise SystemExit(f"[ffs] {args.cameras_config} has no camera with the serial of "
                             f"{', '.join(f'{n} ({SERIALS[n]})' for n in missing)}; pick --cams from "
                             f"{[n for n in args.cams if n not in missing]}")
        cam_cfgs = {n: by_serial[SERIALS[n]] for n in args.cams}
        for n, c in cam_cfgs.items():
            if not c.ir:
                raise SystemExit(f"[ffs] {args.cameras_config}: {c.name} has ir: false -- FFS needs the IR pair")
            check_modes([n], (c.width, c.height), (c.width, c.height), c.fps)
        print(f"[ffs] cameras as in {args.cameras_config}: "
              + ", ".join(f"{n}={c.name} {c.width}x{c.height}@{c.fps}" for n, c in cam_cfgs.items())
              + (f"  FFS input x{args.scale}" if args.scale != 1 else ""))
    else:
        if args.res:
            args.width, args.height = args.res
        ir_size = (args.width, args.height)
        col_size = args.color_res or ir_size
        check_modes(args.cams, ir_size, col_size, args.fps)
        print(f"[ffs] IR {ir_size[0]}x{ir_size[1]}  colour {col_size[0]}x{col_size[1]}  @{args.fps} fps"
              + (f"  FFS input x{args.scale}" if args.scale != 1 else ""))
    print(f"[ffs] extrinsics from {args.config}")
    print(f"[ffs] loading {args.ckpt}")
    ffs = FFS(args.ffs_repo, args.ckpt, args.valid_iters, args.max_disp, args.build_volume)

    cams = []
    try:
        if args.server:
            cams = ServerFeed(args.server, args.cams, args.config, args.max_disp / args.scale).cams
        elif args.cameras_config:
            for n, c in cam_cfgs.items():
                cams.append(StereoCamera(n, SERIALS[n], c.width, c.height, c.fps, c.emitter,
                                         args.config, (c.width, c.height), args.max_disp / args.scale,
                                         cam_cfg=c))
        else:
            for n in args.cams:
                cams.append(StereoCamera(n, SERIALS[n], args.width, args.height, args.fps,
                                         not args.no_emitter, args.config, col_size,
                                         args.max_disp / args.scale))
        t0 = time.time()
        while any(c.get() is None for c in cams):
            if time.time() - t0 > 15:
                missing = [c.name for c in cams if c.get() is None]
                raise RuntimeError(f"no frames from {missing} after 15 s")
            time.sleep(0.05)
        print("[ffs] warming up (the first pass takes several seconds)...")
        f = [c.get() for c in cams]
        for _ in range(2):
            ffs([prep(x[0], args.scale) for x in f], [prep(x[1], args.scale) for x in f])
        worker = Worker(cams, ffs, args)
        try:
            view(worker, args.cams, args)
        except KeyboardInterrupt:
            pass
        finally:
            worker.stop()
    finally:
        for c in cams:
            c.close()          # ServerCamera: stops the shared feed (idempotent)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:      # Ctrl-C during startup
        pass
