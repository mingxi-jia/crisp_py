"""Observe-only, pedal-driven recorder: high-res colour + both IR images per camera.

    python -m record.pedal_record --out /media/<drive>/pedal_recordings [--title demo] [--task ...]

Nothing here commands the robot. Cameras are opened directly (pyrealsense2, see
config/cameras.yaml), so the robot server must run without them:

    ./scripts/start_all.sh --camera-backend ros --no-cameras

Robot state (pose, joints, gripper, F/T) is polled from that server's cheap
/get_state; with no server (or --url none) episodes are camera-only and the
state columns are NaN.

Controls -- the record/recorder_old.py conventions, foot pedal 0x3553:0xb001:

    record pedal  HOLD     record; a new episode starts on press
                  release  stop and keep it
    save pedal             stop if recording (otherwise just reports the last episode)
    delete pedal           stop if recording and delete that episode, otherwise
                           delete the most recent episode of this session
    keyboard  r            split: while recording, save and start the next one
              f            mark the latest episode bad (bad.txt + "bad": true)
              q / Ctrl+C   quit (an episode in progress is saved)
    --no-pedal: hold SPACE = record pedal, x = delete pedal

Any episode shorter than --min-frames (16) is discarded when it stops, however
it stopped. The Tk status window is red "Waiting" / green "Recording" and
flashes "Save" / "Delete".

Episode layout (<out>/<title>_NNN/, same as deploy rollouts, so
`python -m deploy.rollout_review --root <out>` and the batch export work):

    <cam>.mp4               colour, H.264 CRF 18
    <cam>_ir_left.mkv       IR imager 1, 8-bit, lossless FFV1
    <cam>_ir_right.mkv      IR imager 2
    frames.npz              row i = frame i of every file: host time, per-camera
                            device timestamp [ms, global time domain] and frame
                            number, stale mask, and the robot state at that time
    rollout.json            settings, devices, counts, how it ended, and the exposure /
                            gain each sensor reported at the start
  and, once per task folder rather than per episode, in <out>/meta/ (named by
  "meta_dir" in each rollout.json; a session whose configuration differs from
  what is already there writes <out>/meta_002/, ... instead of overwriting):
    camera_config.yaml      copy of the --config file this episode was recorded with
    camera_info.yaml        copy of the --camera-info calibration (poses in the robot
                            base; its intrinsics are for the size it was calibrated at)
    device_calibration.json each device's factory intrinsics at the recorded size
                            (colour, IR left/right), IR->colour extrinsics, baseline

Frames are bundled on the first camera's clock: every frame it delivers takes
the newest frame of each other camera. A camera with nothing new repeats its last
frame and is marked stale, so every file keeps the same frame count.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import yaml

from control.realsense_options import device_calibration, frame_meta  # noqa: F401  (shared with the server)
from deploy.rollout_video import next_rollout_dir, sanitize

REPO = Path(__file__).resolve().parent.parent
PEDAL_VID, PEDAL_PID = 0x3553, 0xB001
MIN_FREE_START_GB = 2.0      # refuse to start an episode below this
MIN_FREE_RUN_GB = 1.0        # stop (and save) a running episode below this
# Bytes written per pixel per frame, measured on the rig (emitter off, CRF 18):
# colour H.264 ~0.05, each lossless IR image ~0.2. Used for the disk check.
BYTES_PER_PX = {"color": 0.05, "ir": 0.2}
DISK_MARGIN = 2.0            # require this many times the expected write rate


def needed_write_mb_s(cfgs) -> float:
    return sum(c.width * c.height * c.fps * (BYTES_PER_PX["color"] + (2 * BYTES_PER_PX["ir"] if c.ir else 0))
               for c in cfgs) / 1e6


def measure_write_mb_s(d: Path, seconds: float = 2.0) -> float:
    """Sequential write speed into d, fsync'd every 8 MB so the page cache
    cannot hide a slow disk. Writes and deletes a temp file (at most 256 MB)."""
    p = d / ".pedal_record_write_test.tmp"
    chunk, done, stop = 1 << 20, [0], threading.Event()
    buf = os.urandom(chunk)

    def run():
        try:
            with open(p, "wb", buffering=0) as f:
                while not stop.is_set() and done[0] < (256 << 20):
                    f.write(buf)
                    if (done[0] + chunk) % (8 << 20) == 0:
                        os.fsync(f.fileno())
                    done[0] += chunk
        finally:
            p.unlink(missing_ok=True)

    t0 = time.time()
    th = threading.Thread(target=run, daemon=True, name="disk-test")
    th.start()
    th.join(seconds)
    stop.set()
    rate = done[0] / 1e6 / (time.time() - t0)
    th.join(seconds)
    p.unlink(missing_ok=True)  # a stalled disk may still be in fsync; don't leave the file behind
    return rate


# ----------------------------------------------------------------- cameras
@dataclass
class CamCfg:
    name: str
    serial: str
    width: int = 1280
    height: int = 720
    fps: int = 15
    ir: bool = True
    emitter: bool = False
    auto_exposure: bool | None = None
    exposure_us: float | None = None
    gain: float | None = None
    # Separate settings for a D455's stereo module (the IR imagers). It is a
    # different sensor from the RGB camera with a different gain scale (16 =
    # 1x there, 64 is RGB's default), so RGB's settings over-expose the IR.
    # All None = the IR uses the settings above (the old behaviour). Ignored on
    # a D405, whose colour and IR come off the same sensor.
    ir_auto_exposure: bool | None = None
    ir_exposure_us: float | None = None
    ir_gain: float | None = None
    # Image options (control/realsense_options.py). None = leave the device as is.
    auto_white_balance: bool | None = None
    white_balance: float | None = None      # K; giving it implies auto off
    brightness: float | None = None
    contrast: float | None = None
    saturation: float | None = None
    sharpness: float | None = None
    gamma: float | None = None
    hue: float | None = None
    backlight_compensation: bool | None = None
    laser_power: float | None = None        # D455 dot projector; only matters with emitter on


def load_config(path: Path) -> list[CamCfg]:
    """Cameras from config/cameras.yaml (or a recorded meta/camera_config.yaml).
    Keys the recorder has no use for (calibration, depth, ...) are ignored."""
    from dataclasses import fields

    known = {f.name for f in fields(CamCfg)} - {"name"}
    data = yaml.safe_load(Path(path).read_text()) or {}
    cams = [CamCfg(name, **{k: v for k, v in cfg.items() if k in known} | {"serial": str(cfg["serial"])})
            for name, cfg in (data.get("cameras") or {}).items()]
    if not cams:
        raise SystemExit(f"{path}: no cameras configured")
    return cams


def has_rgb_sensor(dev) -> bool:
    """True for a D455-style device with a separate RGB sensor; False for a D405."""
    import pyrealsense2 as rs

    return any(s.get_info(rs.camera_info.name) == "RGB Camera" for s in dev.query_sensors())


def apply_options(dev, c: CamCfg) -> None:
    """Emitter / auto exposure / exposure / gain onto every sensor of a device
    that takes them. Same rules as control/realsense_direct.py: exposure_us
    implies manual exposure; the RGB sensor counts exposure in 100 us units,
    the stereo module in us; values are clamped to each sensor's range.
    On a device with a separate RGB sensor the stereo module takes the ir_*
    settings when any is given."""
    import pyrealsense2 as rs
    from control.realsense_options import IMAGE_KEYS, apply_image_options

    apply_image_options(dev, {k: getattr(c, k) for k in IMAGE_KEYS}, c.name)
    separate = has_rgb_sensor(dev)
    rgb = (c.auto_exposure, c.exposure_us, c.gain)
    ir = (c.ir_auto_exposure, c.ir_exposure_us, c.ir_gain)
    if not any(v is not None for v in ir):
        ir = rgb
    elif not separate and ir != rgb:
        print(f"[{c.name}] ir_* settings ignored: colour and IR share one sensor on this camera")
    for sensor in dev.query_sensors():
        role = ir if (separate and sensor.get_info(rs.camera_info.name) == "Stereo Module") else rgb
        auto, exposure_us, gain = role
        auto = False if (auto is None and exposure_us is not None) else auto
        try:
            if sensor.supports(rs.option.emitter_enabled):
                sensor.set_option(rs.option.emitter_enabled, 1.0 if c.emitter else 0.0)
            if auto is not None and sensor.supports(rs.option.enable_auto_exposure):
                sensor.set_option(rs.option.enable_auto_exposure, 1.0 if auto else 0.0)
            if auto is not True and exposure_us is not None and sensor.supports(rs.option.exposure):
                rng = sensor.get_option_range(rs.option.exposure)
                v = exposure_us / 100.0 if rng.max <= 10000 else exposure_us
                sensor.set_option(rs.option.exposure, max(rng.min, min(rng.max, v)))
            if auto is not True and gain is not None and sensor.supports(rs.option.gain):
                rng = sensor.get_option_range(rs.option.gain)
                sensor.set_option(rs.option.gain, max(rng.min, min(rng.max, gain)))
        except Exception as e:
            print(f"[{c.name}] could not set options on {sensor.get_info(rs.camera_info.name)}: {e}")


@dataclass
class Sample:
    seq: int
    host_t: float
    ts_ms: float
    frame_no: int
    color: np.ndarray
    ir_left: np.ndarray | None
    ir_right: np.ndarray | None


class Camera:
    """One RealSense: colour (+ IR 1/2) in one pipeline, newest frameset kept in memory."""

    def __init__(self, cfg: CamCfg):
        self.cfg = cfg
        self.latest: Sample | None = None
        self.error: str | None = None
        self.model = "?"
        self.device = None
        self.calibration: dict = {}
        self.meta: dict = {}                 # newest frame's exposure/gain as the sensors report them
        self._rgb_100us = True
        self._seq = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"cam-{cfg.name}")

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5.0)

    def wait_new(self, after_seq: int, timeout: float) -> Sample | None:
        with self._cond:
            self._cond.wait_for(lambda: self.latest is not None and self.latest.seq > after_seq,
                                timeout=timeout)
            s = self.latest
            return s if s is not None and s.seq > after_seq else None

    def _open(self):
        import pyrealsense2 as rs

        c = self.cfg
        rc = rs.config()
        rc.enable_device(c.serial)
        rc.enable_stream(rs.stream.color, c.width, c.height, rs.format.rgb8, c.fps)
        if c.ir:
            rc.enable_stream(rs.stream.infrared, 1, c.width, c.height, rs.format.y8, c.fps)
            rc.enable_stream(rs.stream.infrared, 2, c.width, c.height, rs.format.y8, c.fps)
        pipe = rs.pipeline()
        profile = pipe.start(rc)
        dev = profile.get_device()
        self.model = dev.get_info(rs.camera_info.name)
        apply_options(dev, c)
        self.device = dev                    # for live option changes (record/tune_cameras.py)
        self.calibration = device_calibration(profile, c)
        # D455 colour has its own RGB sensor (exposure metadata in 100 us units);
        # the D405's colour comes off the stereo module (us).
        self._rgb_100us = any(s.get_info(rs.camera_info.name) == "RGB Camera" for s in dev.query_sensors())
        return pipe

    def _run(self):
        backoff = 1.0
        while not self._stop.is_set():
            pipe = None
            try:
                pipe = self._open()
                self.error, backoff = None, 1.0
                while not self._stop.is_set():
                    ok, fs = pipe.try_wait_for_frames(2000)
                    if not ok:
                        raise RuntimeError("no frames for 2 s")
                    cf = fs.get_color_frame()
                    if not cf:
                        continue
                    # Copies: the SDK recycles frame buffers once the frameset is dropped.
                    color = np.asanyarray(cf.get_data()).copy()
                    irl = irr = f1 = None
                    if self.cfg.ir:
                        f1, f2 = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
                        irl = np.asanyarray(f1.get_data()).copy() if f1 else None
                        irr = np.asanyarray(f2.get_data()).copy() if f2 else None
                    self.meta = frame_meta(cf, f1, self._rgb_100us)
                    with self._cond:
                        self._seq += 1
                        self.latest = Sample(self._seq, time.time(), cf.get_timestamp(),
                                             cf.get_frame_number(), color, irl, irr)
                        self._cond.notify_all()
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                hint = ("  <- another process holds this camera (robot server? start it with "
                        "`start_all.sh --camera-backend ros --no-cameras`)"
                        if "busy" in str(e).lower() else "")
                print(f"\n[{self.cfg.name}] {self.error}; reopening in {backoff:.0f} s{hint}")
                if self._stop.wait(backoff):
                    break
                backoff = min(2 * backoff, 10.0)
            finally:
                if pipe is not None:
                    try:
                        pipe.stop()
                    except Exception:
                        pass


# ----------------------------------------------------------------- robot state
STATE_FIELDS = {"tcp_pos": 3, "tcp_quat_xyzw": 4, "joint_values": 7, "ft_wrench": 6}


class StatePoller:
    """Newest /get_state from the robot server, polled in the background (never blocks a frame)."""

    def __init__(self, url: str | None, hz: float = 30.0):
        self.url, self.period = url, 1.0 / hz
        self.latest: dict | None = None
        self.connected = False
        self._stop = threading.Event()
        if url:
            threading.Thread(target=self._run, daemon=True, name="robot-state").start()

    def stop(self):
        self._stop.set()

    def _run(self):
        from control.robot_client import RobotClient

        client, warned = None, False
        while not self._stop.is_set():
            try:
                if client is None:
                    client = RobotClient(self.url, timeout=2.0)
                    print(f"\nrobot state: connected to {self.url}")
                s = client.get_state()
                self.latest = {"t": time.time(), "tcp_pos": s.ee_position,
                               "tcp_quat_xyzw": s.ee_quat_xyzw, "joint_values": s.joint_values,
                               "ft_wrench": s.ft_wrench, "gripper": s.gripper_value,
                               "gripper_width_mm": s.gripper_width_mm}
                self.connected, warned = True, False
                self._stop.wait(self.period)
            except Exception as e:
                if not warned:
                    print(f"\nrobot state unavailable ({type(e).__name__}); "
                          f"recording cameras only, retrying every 2 s")
                    warned = True
                client, self.connected, self.latest = None, False, None
                self._stop.wait(2.0)


def _vec(v, n):
    a = None if v is None else np.asarray(v, float).ravel()
    return a if a is not None and a.size == n else np.full(n, np.nan)


# ----------------------------------------------------------------- writing
class CamWriter:
    """Encodes one camera's colour (+ IR) on its own thread, fed through a bounded queue."""

    def __init__(self, d: Path, cfg: CamCfg, fps: float, crf: int, qsize: int):
        import av

        self.cfg, self.q = cfg, queue.Queue(maxsize=qsize)
        self.error: str | None = None
        rate = Fraction(fps).limit_denominator(1000)
        self._out = []
        self.closing = threading.Event()   # no more frames coming: drain, then close the files
        self.abort = threading.Event()     # drop whatever is still queued (Ctrl+C twice while saving)
        self.written = 0                   # frames actually encoded into every file of this camera
        # Set by the writer thread once its files are closed. Not Thread.is_alive():
        # a Ctrl+C landing inside Thread.join() can leave is_alive() False while the
        # thread is still writing (CPython 3.11), and the files would never be closed.
        self.done = threading.Event()
        c = av.open(str(d / f"{cfg.name}.mp4"), "w", options={"movflags": "+faststart"})
        s = c.add_stream("libx264", rate=rate)
        s.width, s.height, s.pix_fmt = cfg.width, cfg.height, "yuv420p"
        s.options = {"crf": str(crf), "preset": "veryfast"}
        s.gop_size = max(1, int(round(fps)))
        self._out.append((c, s, "rgb24"))
        if cfg.ir:
            for side in ("left", "right"):
                c = av.open(str(d / f"{cfg.name}_ir_{side}.mkv"), "w")
                s = c.add_stream("ffv1", rate=rate)
                s.width, s.height, s.pix_fmt = cfg.width, cfg.height, "gray"
                s.options = {"level": "3", "slices": "4", "slicecrc": "1", "g": "1"}
                self._out.append((c, s, "gray"))
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"write-{cfg.name}")
        self._thread.start()

    def _run(self):
        try:
            self._loop()
        finally:
            self.done.set()

    def _loop(self):
        import av

        while True:
            try:
                item = self.q.get(timeout=0.2)
            except queue.Empty:
                if self.closing.is_set():
                    break
                continue
            if self.error or self.abort.is_set():
                continue
            try:
                for (c, s, fmt), img in zip(self._out, item):
                    for pkt in s.encode(av.VideoFrame.from_ndarray(img, format=fmt)):
                        c.mux(pkt)
                self.written += 1
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                print(f"\n[{self.cfg.name}] writer failed: {self.error}")
        # Flush the encoders and close the files here, on the writer thread,
        # so the caller only ever waits and can be interrupted safely.
        for c, s, _ in self._out:
            try:
                if not self.error:
                    for pkt in s.encode():
                        c.mux(pkt)
            except Exception as e:
                self.error = self.error or f"{type(e).__name__}: {e}"
            finally:
                try:
                    c.close()
                except Exception as e:
                    self.error = self.error or f"close: {type(e).__name__}: {e}"

    @property
    def alive(self) -> bool:
        return not self.done.is_set()


def shared_meta(task_dir: Path, files: dict[str, bytes]) -> Path:
    """The folder under `task_dir` holding exactly `files`, written once and
    shared by every episode recorded with the same configuration.

    <task_dir>/meta is the first set. If a later session's files differ at all
    (a retuned camera, a new calibration, another impedance profile) they go
    to meta_002, meta_003, ... rather than overwriting what earlier episodes
    were recorded with. Each episode's rollout.json names its folder."""
    n = 1
    while True:
        d = task_dir / ("meta" if n == 1 else f"meta_{n:03d}")
        if not d.exists():
            d.mkdir(parents=True)
            for name, data in files.items():
                (d / name).write_bytes(data)
            return d
        have = {p.name: p.read_bytes() for p in d.iterdir() if p.is_file()}
        if have == files:
            return d
        n += 1


class Episode:
    def __init__(self, d: Path, cams: list[Camera], fps: float, args, info: dict):
        self.dir, self.cams, self.fps = d, cams, fps
        self.info = dict(info)          # per episode: "bad" must not leak into the next one
        self.writers = [CamWriter(d, c.cfg, fps, args.crf, args.queue) for c in cams]
        # For future reference: the camera config this was recorded with and the
        # calibration (intrinsics + poses) in force, as copies of the files
        # themselves. They are the same for every episode of a session, so they
        # live once in the task folder (see shared_meta), not in each episode.
        files: dict[str, bytes] = {}
        for src, name in ((args.config, "camera_config.yaml"), (args.camera_info, "camera_info.yaml")):
            if src and Path(src).is_file():
                files[name] = Path(src).read_bytes()
                self.info[f"{name[:-5]}_source"] = str(Path(src).resolve())
            elif src:
                print(f"\n[meta] {src} not found; not copied")
        # camera_info.yaml's intrinsics are for whatever size it was calibrated at;
        # these are the device's own, at the size actually recorded.
        files["device_calibration.json"] = (json.dumps(
            {c.cfg.name: c.calibration for c in cams}, indent=2) + "\n").encode()
        for name, data in (getattr(args, "extra_meta", None) or {}).items():
            files[name] = data if isinstance(data, bytes) else str(data).encode()
        meta_dir = shared_meta(d.parent, files)
        self.info["meta_dir"] = f"../{meta_dir.name}"          # relative to this episode
        self.info["meta_files"] = sorted(files)
        # What each sensor reported when this episode began: per episode.
        self.info["sensors_at_start"] = {c.cfg.name: dict(c.meta) for c in cams}
        self.rows: dict[str, list] = {k: [] for k in (
            "t", "cam_ts_ms", "cam_frame", "stale", "state_t", "gripper", "gripper_width_mm",
            *STATE_FIELDS)}
        self.dropped = 0
        self.t_start, self.t_end = time.time(), None
        self.status = "recording"
        self.write_json()

    @property
    def n_frames(self):
        return len(self.rows["t"])

    def add(self, samples: list[Sample], stale: list[bool], state: dict | None) -> bool:
        if any(w.q.full() for w in self.writers):   # drop the whole bundle: files stay aligned
            self.dropped += 1
            return False
        for w, s in zip(self.writers, samples):
            w.q.put_nowait([s.color] + ([s.ir_left, s.ir_right] if w.cfg.ir else []))
        r = self.rows
        r["t"].append(samples[0].host_t if not stale[0] else time.time())
        r["cam_ts_ms"].append([s.ts_ms for s in samples])
        r["cam_frame"].append([s.frame_no for s in samples])
        r["stale"].append(stale)
        st = state or {}
        r["state_t"].append(st.get("t", np.nan))
        r["gripper"].append(np.nan if st.get("gripper") is None else float(st["gripper"]))
        r["gripper_width_mm"].append(np.nan if st.get("gripper_width_mm") is None
                                     else float(st["gripper_width_mm"]))
        for k, n in STATE_FIELDS.items():
            r[k].append(_vec(st.get(k), n))
        return True

    def _save_tables(self):
        if self.n_frames:
            names = [c.cfg.name for c in self.cams]
            np.savez_compressed(self.dir / "frames.npz", cameras=np.array(names),
                                **{k: np.asarray(v) for k, v in self.rows.items()})

    def finish(self, status: str) -> None:
        """Write the per-frame table first, then wait for the video writers to
        drain their backlog, showing progress. Ctrl+C once: keep saving. Twice:
        drop the frames not written yet; the episode is kept, cut to what is on disk."""
        self.t_end = time.time()
        self.status = "saving"
        self._save_tables()                  # survives even if the process dies below
        self.write_json()
        for w in self.writers:
            w.closing.set()
        aborted, warned, t_print = False, False, 0.0
        while any(w.alive for w in self.writers):
            try:
                if time.time() - t_print > 0.5:
                    t_print = time.time()
                    left = max(w.q.qsize() for w in self.writers)
                    what = "closing files" if left == 0 or aborted else f"{left} frames left to write"
                    print(f"\r  saving {self.dir.name}: {what} ...{'':30}", end="", flush=True)
                next(w for w in self.writers if w.alive).done.wait(0.25)
            except KeyboardInterrupt:
                if aborted:
                    continue
                if not warned:
                    warned = True
                    print(f"\n  still writing video to {self.dir.parent} -- Ctrl+C again to drop "
                          f"the frames not written yet (the episode is kept, shorter)")
                else:
                    aborted = True
                    for w in self.writers:
                        w.abort.set()
                    print("\n  dropping the unwritten frames, closing files ...")
        written = min(w.written for w in self.writers)
        n = self.n_frames
        if written < n:                      # keep table and videos the same length
            for k in self.rows:
                self.rows[k] = self.rows[k][:written]
            status += f" (video cut short: {written} of {n} frames written)"
        self.status = status
        self._save_tables()
        self.write_json(frames_written={w.cfg.name: w.written for w in self.writers})

    def write_json(self, **extra):
        stale = np.asarray(self.rows["stale"], bool).reshape(-1, len(self.cams))
        cams = [c.cfg for c in self.cams]
        meta = {
            **self.info,
            "dir": str(self.dir.resolve()),
            "cameras": [c.name for c in cams],
            "fps": self.fps,
            "n_frames": self.n_frames,
            "video_seconds": self.n_frames / self.fps,
            "start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t_start)),
            "wall_seconds": (self.t_end or time.time()) - self.t_start,
            "dropped_bundles": self.dropped,
            "stale_frames": {c.name: int(stale[:, i].sum()) for i, c in enumerate(cams)}
                            if len(stale) else {},
            "writer_errors": {w.cfg.name: w.error for w in self.writers if w.error},
            "devices": {c.cfg.name: {"serial": c.cfg.serial, "model": c.model,
                                     "size": [c.cfg.width, c.cfg.height], "fps": c.cfg.fps,
                                     "ir": c.cfg.ir, "emitter": c.cfg.emitter}
                        for c in self.cams},
            "files": {c.name: {"color": f"{c.name}.mp4",
                               **({"ir_left": f"{c.name}_ir_left.mkv",
                                   "ir_right": f"{c.name}_ir_right.mkv"} if c.ir else {})}
                      for c in cams},
            "status": self.status,
            **extra,
        }
        tmp = self.dir / ".rollout.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2, default=str) + "\n")
        tmp.replace(self.dir / "rollout.json")


# ----------------------------------------------------------------- recorder
class Recorder:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out).expanduser().resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.title = sanitize(args.title)
        self.cfgs = load_config(args.config)
        self.fps = float(self.cfgs[0].fps)
        need = needed_write_mb_s(self.cfgs)
        if args.skip_disk_check:
            print(f"Disk:    check skipped (recording needs ~{need:.0f} MB/s)")
        else:
            print(f"Disk:    testing write speed of {self.out} ...", end="", flush=True)
            rate = measure_write_mb_s(self.out)
            print(f"\rDisk:    {rate:.0f} MB/s write; recording needs ~{need:.0f} MB/s{'':20}")
            if rate < DISK_MARGIN * need:
                raise SystemExit(
                    f"\n{self.out} writes at {rate:.1f} MB/s, below the {DISK_MARGIN * need:.0f} MB/s "
                    f"needed to record safely (~{need:.0f} MB/s + margin): the writers would fall "
                    f"behind and the episode would take minutes to save.\n"
                    f"Use a faster or emptier disk (a nearly full exFAT drive is very slow), or "
                    f"pass --skip-disk-check to record anyway.")
        self.cams = [Camera(c).start() for c in self.cfgs]
        url = None if str(args.url).lower() in ("", "none") else args.url
        self.state = StatePoller(url)
        self.cmds: queue.Queue[str] = queue.Queue()
        self.episode: Episode | None = None
        self.last_dir: Path | None = None     # newest kept episode of this session
        self._lock = threading.Lock()         # episode start/stop vs the bundler
        self._quit = threading.Event()
        self.info = {
            "title": self.title, "kind": "pedal_recording", "task": args.task,
            "notes": args.notes, "config": str(Path(args.config).resolve()),
            "robot_url": url, "host": socket.gethostname(), "git_commit": _git_commit(),
            "gripper_convention": "gripper = robot server gripper_value, 1 = closed",
            "tcp_frame": "robot end-effector frame (RobotClient.get_state ee_position)",
            "clock_camera": self.cfgs[0].name,
            "args": vars(args),
        }
        threading.Thread(target=self._bundler, daemon=True, name="bundler").start()

    # -- frames -----------------------------------------------------------
    def _bundler(self):
        master, others = self.cams[0], self.cams[1:]
        last_seq = {c.cfg.name: 0 for c in self.cams}
        timeout = 1.5 / self.fps
        while not self._quit.is_set():
            m = master.wait_new(last_seq[master.cfg.name], timeout)
            samples, stale = [], []
            for cam in [master, *others]:
                s = m if cam is master and m is not None else cam.latest
                if s is None:
                    break
                fresh = s.seq > last_seq[cam.cfg.name] and time.time() - s.host_t < 0.5
                last_seq[cam.cfg.name] = max(last_seq[cam.cfg.name], s.seq)
                samples.append(s)
                stale.append(not fresh)
            else:
                with self._lock:
                    ep = self.episode
                    if ep is not None:
                        ep.add(samples, stale, self.state.latest)

    def cameras_missing(self) -> list[str]:
        return [c.cfg.name for c in self.cams if c.latest is None or time.time() - c.latest.host_t > 1.0]

    # -- episode commands ---------------------------------------------------
    def start_episode(self):
        if self.episode is not None:
            return
        missing = self.cameras_missing()
        if missing:
            print(f"\nCannot start: no frames from {', '.join(missing)}")
            return
        free = shutil.disk_usage(self.out).free / 1e9
        if free < MIN_FREE_START_GB:
            print(f"\nCannot start: only {free:.1f} GB free on {self.out}")
            return
        d = next_rollout_dir(self.out, self.title)
        ep = Episode(d, self.cams, self.fps, self.args, self.info)
        with self._lock:
            self.episode = ep
        print(f"\n● Recording {d.name}")

    def stop_episode(self, discard: bool = False, reason: str = "saved") -> Path | None:
        with self._lock:
            ep, self.episode = self.episode, None
        if ep is None:
            return None
        ep.finish("discarded" if discard else reason)
        n = ep.n_frames
        if discard or n < self.args.min_frames:
            shutil.rmtree(ep.dir, ignore_errors=True)
            why = "deleted" if discard else f"discarded: only {n} frames (min {self.args.min_frames})"
            print(f"\n✗ {ep.dir.name} {why}")
            return None
        self.last_dir = ep.dir
        extra = f", {ep.dropped} dropped" if ep.dropped else ""
        print(f"\n■ Saved {ep.dir}  ({n} frames, {n / self.fps:.1f} s{extra})")
        return ep.dir

    def delete_latest(self):
        if self.episode is not None:
            self.stop_episode(discard=True)
            return
        d, self.last_dir = self.last_dir, None
        if d is None or not d.exists():
            print("\nDelete: no episode from this session to delete")
            return
        shutil.rmtree(d)
        print(f"\n✗ Deleted {d}")

    def mark_bad(self):
        d = self.episode.dir if self.episode is not None else self.last_dir
        if d is None:
            print("\nMark bad: no episode yet")
            return
        (d / "bad.txt").write_text("Bad quality data marked by user\n")
        if self.episode is not None:
            self.episode.info["bad"] = True
        else:
            p = d / "rollout.json"
            meta = json.loads(p.read_text())
            meta["bad"] = True
            p.write_text(json.dumps(meta, indent=2, default=str) + "\n")
        print(f"\n⚑ Marked bad: {d.name}")

    def handle(self, cmd: str):
        if cmd == "start":
            self.start_episode()
        elif cmd == "stop":
            self.stop_episode()
        elif cmd == "save":
            if self.episode is not None:
                self.stop_episode()
            else:
                print(f"\nEpisode saved: {self.last_dir}")
        elif cmd == "delete":
            self.delete_latest()
        elif cmd == "split":
            if self.episode is not None:
                self.stop_episode()
                self.start_episode()
        elif cmd == "bad":
            self.mark_bad()
        elif cmd == "quit":
            self._quit.set()

    # -- main loop ------------------------------------------------------------
    def run(self):
        print(f"Cameras: " + ", ".join(f"{c.name} {c.width}x{c.height}@{c.fps}"
                                        f"{' +IR L/R' if c.ir else ''}" for c in self.cfgs))
        print(f"Output:  {self.out}/{self.title}_NNN   "
              f"({shutil.disk_usage(self.out).free / 1e9:.0f} GB free)")
        last_print = 0.0
        try:
            while not self._quit.is_set():
                try:
                    self.handle(self.cmds.get(timeout=0.1))
                except queue.Empty:
                    pass
                ep = self.episode
                if ep is not None and shutil.disk_usage(self.out).free / 1e9 < MIN_FREE_RUN_GB:
                    print("\nDisk almost full: stopping")
                    self.stop_episode(reason="stopped: disk full")
                if time.time() - last_print > 0.25:
                    last_print = time.time()
                    robot = "robot ok" if self.state.connected else "no robot"
                    if ep is not None:
                        backlog = max(w.q.qsize() for w in ep.writers)
                        slow = "  !! DISK TOO SLOW" if backlog > self.args.queue // 2 else ""
                        line = (f"● REC {ep.dir.name}  {ep.n_frames:5d} fr  "
                                f"{ep.n_frames / self.fps:6.1f} s  drop {ep.dropped}  "
                                f"queue {backlog}  {robot}{slow}")
                    else:
                        waiting = self.cameras_missing()
                        line = (f"  waiting  {robot}  "
                                + (f"no frames: {', '.join(waiting)}" if waiting else "cameras ok"))
                    print(f"\r{line:<100}", end="", flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_episode(reason="saved (quit)")
            self._quit.set()
            self.state.stop()
            for c in self.cams:
                c.stop()
            print("\nbye")


# ----------------------------------------------------------------- inputs
def start_pedal(rec: Recorder):
    """PedalListenerGUI (record/pedal_gui_driver.py) in its own thread; callbacks only enqueue."""
    import hid

    try:
        h = hid.device()
        h.open(PEDAL_VID, PEDAL_PID)
        h.close()
    except Exception as e:
        raise SystemExit(f"Foot pedal {PEDAL_VID:04x}:{PEDAL_PID:04x} not found or not "
                         f"accessible ({e}). Plug it in, or run with --no-pedal.")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pedal_gui_driver import PedalListenerGUI

    listener = PedalListenerGUI(config={
        "VENDOR_ID": PEDAL_VID, "PRODUCT_ID": PEDAL_PID,
        "on_record_start_callback": lambda: rec.cmds.put("start"),
        "on_record_stop_callback": lambda: rec.cmds.put("stop"),
        "on_save_callback": lambda: rec.cmds.put("save"),
        "on_delete_callback": lambda: rec.cmds.put("delete"),
    }, run_in_thread=True)
    # The driver prints every HID report ("Processing data: [...]"), which would
    # break the status line; drop just that line.
    import builtins
    import pedal_gui_driver as pgd

    def _quiet(*a, **k):
        if not (a and str(a[0]).startswith("Processing data")):
            builtins.print(*a, **k)
    pgd.print = _quiet
    listener.thread = threading.Thread(target=listener.start, daemon=True, name="pedal")
    listener.thread.start()
    return listener


def start_keyboard(rec: Recorder, space_pedal: bool):
    from pynput import keyboard

    held = {"space": False}

    def on_press(key):
        ch = getattr(key, "char", None)
        if ch == "r":
            rec.cmds.put("split")
        elif ch == "f":
            rec.cmds.put("bad")
        elif ch == "q":
            rec.cmds.put("quit")
        elif space_pedal and ch == "x":
            rec.cmds.put("delete")
        elif space_pedal and key == keyboard.Key.space and not held["space"]:
            held["space"] = True                 # key repeat sends many presses
            rec.cmds.put("start")

    def on_release(key):
        if space_pedal and key == keyboard.Key.space and held["space"]:
            held["space"] = False
            rec.cmds.put("stop")

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    return listener


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True,
                   help="where episodes go, e.g. a folder on the external drive (required)")
    p.add_argument("--title", default="episode", help="episode folder prefix: <out>/<title>_NNN")
    p.add_argument("--task", default="", help="task description stored in rollout.json")
    p.add_argument("--notes", default="")
    p.add_argument("--config", default=str(REPO / "config" / "cameras.yaml"))
    p.add_argument("--url", default="http://localhost:7000",
                   help="robot server for state ('none' = cameras only)")
    p.add_argument("--min-frames", type=int, default=16)
    p.add_argument("--crf", type=int, default=18, help="colour H.264 quality (lower = better)")
    p.add_argument("--queue", type=int, default=45, help="per-camera writer backlog [frames]")
    p.add_argument("--camera-info", default=str(REPO / "config" / "camera_info.yaml"),
                   help="calibration file copied into every episode as camera_info.yaml "
                        "('' = don't copy)")
    p.add_argument("--skip-disk-check", action="store_true",
                   help="don't test the --out disk's write speed at startup")
    p.add_argument("--no-pedal", action="store_true",
                   help="no foot pedal: hold SPACE to record, x = delete")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rec = Recorder(args)
    pedal = None if args.no_pedal else start_pedal(rec)
    kb = start_keyboard(rec, space_pedal=args.no_pedal)
    print("Hold the record pedal to record; release saves. Save pedal = stop, delete pedal = "
          "delete latest. Keys: r split, f mark bad, q quit."
          + ("  [--no-pedal: hold SPACE to record, x delete]" if args.no_pedal else ""))
    try:
        rec.run()
    finally:
        kb.stop()
        if pedal is not None:
            pedal.request_stop()          # Tk must be torn down on its own thread
            pedal.thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
