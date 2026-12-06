"""Per-rollout camera videos for deploy_sphere (and any other deploy loop).

Each rollout gets its own folder under the video root:

    rollouts/<task>/<title>_001/
        cam1.mp4  agentview.mp4  inhand.mp4    one H.264 MP4 per camera, at the
                                               robot server's resolution
        frames.npz     per video frame: wall time, TCP pose, gripper_value as the server reports it, and which
                       cameras were stale (frame i of every MP4 = row i)
        rollout.json   title, checkpoint, config, args, start / end, frames,
                       how it ended

<title> is --title, or else the checkpoint's name: the run folder plus the
checkpoint file, e.g. .../vla1_..._s0/checkpoints/epoch_0200.ckpt ->
vla1_..._s0_epoch_0200, and a pi0.5 step folder .../pi05_..._25k/24999 ->
pi05_..._25k_24999. The number is the next free one for that title.

Frames come from the robot server over HTTP in a background thread (its own
RobotClient: a requests session is not thread-safe), so the control loop never
waits on video encoding. A stale or missing camera repeats its last frame (black
before the first) and frames.npz marks it, so the MP4s stay aligned.
"""

import json
import os
import re
import threading
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

DEFAULT_ROOT = "rollouts"
CRF = 23


def checkpoint_title(ckpt: str) -> str:
    """A readable name for a checkpoint path (see the module docstring)."""
    p = Path(str(ckpt).rstrip("/"))
    stem = p.stem if p.suffix == ".ckpt" else p.name
    parent = p.parent
    if parent.name == "checkpoints":
        parent = parent.parent
    return sanitize(f"{parent.name}_{stem}" if parent.name else stem)


def sanitize(title: str) -> str:
    """Spaces, slashes and other odd characters -> '_' (a title must be one folder name)."""
    t = re.sub(r"[^A-Za-z0-9._+-]+", "_", str(title).strip()).strip("._")
    if not t:
        raise ValueError(f"title {title!r} has no usable characters")
    return t


def find_rollouts(root: str | os.PathLike) -> dict[str, Path]:
    """Every rollout under `root`, as {id: folder}. A rollout is a folder with a
    rollout.json; it sits in a task folder (id "<task>/<name>") or, as before the
    task folders existed, directly in `root` (id "<name>")."""
    root, found = Path(root), {}
    for p in sorted(root.iterdir()) if root.is_dir() else []:
        if not p.is_dir() or p.name.startswith("."):
            continue
        if (p / "rollout.json").is_file():
            found[p.name] = p
            continue
        for q in sorted(p.iterdir()):
            if q.is_dir() and (q / "rollout.json").is_file():
                found[f"{p.name}/{q.name}"] = q
    return found


def next_rollout_dir(root: str | os.PathLike, title: str) -> Path:
    """root/<title>_NNN for the first NNN (from 001) not taken yet; created, so two runs cannot share it."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    pat = re.compile(re.escape(title) + r"_(\d{3,})$")
    taken = [int(m.group(1)) for d in root.iterdir() if (m := pat.match(d.name))]
    n = max(taken, default=0) + 1
    while True:
        d = root / f"{title}_{n:03d}"
        try:
            d.mkdir()
            return d
        except FileExistsError:
            n += 1


class RolloutRecorder:
    """Samples the robot server's cameras at `fps` and writes one MP4 per camera."""

    def __init__(self, url: str, camera_names: list[str], out_dir: Path, fps: float = 15.0,
                 info: dict | None = None):
        self.url, self.cameras, self.dir = url, list(camera_names), Path(out_dir)
        self.fps = float(fps)
        self.info = dict(info or {})
        self._stop = threading.Event()
        self._thread = None
        self._stopped = False
        self._containers, self._streams, self._last = {}, {}, {}
        self.rows = {"t": [], "tcp_pos": [], "tcp_quat_xyzw": [], "gripper": [], "stale": []}
        self.error = None
        self.late = 0          # ticks where fetching + encoding took longer than 1 / fps
        self.t_start = self.t_end = None

    @property
    def n_frames(self) -> int:
        return len(self.rows["t"])

    # ------------------------------------------------------------ lifecycle
    def start(self):
        from control.robot_client import RobotClient

        self._client = RobotClient(self.url)
        self.t_start = time.time()
        self._save_marks()
        self._write_json(status="recording")
        self._thread = threading.Thread(target=self._run, daemon=True, name="rollout-video")
        self._thread.start()
        return self

    def stop(self, ended: str = "finished", extra: dict | None = None) -> Path:
        """Stop sampling, close the MP4s and write rollout.json. A second call changes nothing."""
        if self._stopped:
            return self.dir
        self._stopped = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None
        for name, c in list(self._containers.items()):
            try:
                for packet in self._streams[name].encode():
                    c.mux(packet)
            finally:
                c.close()
        self._containers.clear()
        if self.t_end is None:
            self.t_end = time.time()
        if self.n_frames:
            np.savez_compressed(self.dir / "frames.npz", cameras=np.array(self.cameras),
                                **{k: np.asarray(v) for k, v in self.rows.items()})
        self._write_json(status=ended, **(extra or {}))
        return self.dir

    # ------------------------------------------------------------ internals
    def _save_marks(self):
        """Copy what is drawn on the panel's camera feeds (randomization
        positions and the like) into the rollout as marks.json."""
        try:
            m = self._client.marks()
        except Exception:
            return                      # a server from before /marks existed
        if not any(m.get("marks", {}).values()):
            return
        with open(self.dir / "marks.json", "w") as f:
            json.dump({"coordinates": "fractions of the image: u right, v down, 0..1; "
                                      "a circle is centre a through point b",
                       "updated": m.get("updated"), "marks": m["marks"]}, f, indent=1)
        self.info["marks_file"] = "marks.json"

    def _open(self, name: str, h: int, w: int):
        import av

        c = av.open(str(self.dir / f"{name}.mp4"), "w", options={"movflags": "+faststart"})
        s = c.add_stream("libx264", rate=Fraction(self.fps).limit_denominator(1000))
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.options = {"crf": str(CRF)}
        s.gop_size = max(1, int(round(self.fps)))
        self._containers[name], self._streams[name] = c, s

    def _frame(self, obs, name: str) -> tuple[np.ndarray | None, bool]:
        f = (obs.cameras or {}).get(name)
        rgb = None if f is None or f.stale else f.rgb
        if rgb is not None:
            rgb = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
            self._last[name] = rgb
            return rgb, False
        return self._last.get(name), True

    def _run(self):
        import av

        period = 1.0 / self.fps
        nxt = time.perf_counter()
        try:
            while not self._stop.is_set():
                obs = self._client.get_obs(include_depth=False)
                frames = {n: self._frame(obs, n) for n in self.cameras}
                if not self._containers:
                    shapes = {n: f.shape[:2] for n, (f, _) in frames.items() if f is not None}
                    if len(shapes) < len(self.cameras):   # wait until every camera has shown one frame
                        nxt += period
                        time.sleep(max(0.0, nxt - time.perf_counter()))
                        continue
                    for n in self.cameras:
                        self._open(n, *shapes[n])
                stale = []
                for n in self.cameras:
                    rgb, is_stale = frames[n]
                    h, w = self._streams[n].height, self._streams[n].width
                    if rgb is None or rgb.shape[:2] != (h, w):
                        rgb, is_stale = np.zeros((h, w, 3), np.uint8), True
                    for packet in self._streams[n].encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                        self._containers[n].mux(packet)
                    stale.append(is_stale)
                self.rows["t"].append(time.time())
                self.rows["tcp_pos"].append(np.asarray(obs.ee_position, float) if obs.ee_position is not None
                                            else np.full(3, np.nan))
                self.rows["tcp_quat_xyzw"].append(np.asarray(obs.ee_quat_xyzw, float)
                                                  if obs.ee_quat_xyzw is not None else np.full(4, np.nan))
                g = obs.gripper_value
                self.rows["gripper"].append(np.nan if g is None else float(g))
                self.rows["stale"].append(stale)
                nxt += period
                wait = nxt - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                else:
                    self.late += 1
                    nxt = time.perf_counter()     # fell behind: keep the rate, do not burst to catch up
        except Exception as e:                    # never take the control loop down with the video
            self.error = f"{type(e).__name__}: {e}"
            print(f"\n[video] recording stopped: {self.error}")
        finally:
            self.t_end = time.time()

    def _write_json(self, **status):
        stale = np.asarray(self.rows["stale"], bool).reshape(-1, len(self.cameras))
        info = {
            **self.info,
            "dir": str(self.dir.resolve()),
            "cameras": self.cameras,
            "fps": self.fps,
            "n_frames": self.n_frames,
            "video_seconds": self.n_frames / self.fps,
            "start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t_start)) if self.t_start else None,
            "wall_seconds": (self.t_end or time.time()) - self.t_start if self.t_start else None,
            "late_frames": self.late,
            "stale_frames": {n: int(stale[:, i].sum()) for i, n in enumerate(self.cameras)} if len(stale) else {},
            "video_error": self.error,
            **status,
        }
        with open(self.dir / "rollout.json", "w") as f:
            json.dump(info, f, indent=2, default=str)
