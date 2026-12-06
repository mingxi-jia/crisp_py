"""Kinesthetic recorder gated by the Franka Pilot buttons on the arm.

    ./scripts/start_all.sh --config candy_sort_fci_programming
    python -m record.pilot_record --out <dir> [--title demo] [--task ...]

Meant for the fci_programming controller (zero stiffness, free drive): you
move the arm by hand. Besides reading the server (GET /frames + /get_state),
this process only commands the gripper and, on UP, homes the robot.

A window (pygame) is always open: it shows the recorder state (idle / recording /
homing, frames, gripper, whether the Pilot topic is live, what was saved) and
lets you pick, per Pilot button, what it does. The mapping is saved to
config/pilot_buttons.json (--buttons-config) as soon as you change it.
Defaults (/franka/pilot_buttons, sensor_msgs/Joy; rising edge only):

    CIRCLE   start recording; again: stop and save
    DOWN     toggle the gripper open / closed (recording or not)
    UP       home the robot (opens the gripper). While recording, the episode
             is stopped and saved first, so the trip home is not in it.
             Presses made while homing are ignored.
    other buttons: nothing; also available: "discard current episode"

Only the Pilot buttons trigger actions: there are no keyboard shortcuts and
the window has no action buttons (clicking a pad button only remaps it).
Closing the window or Ctrl+C quits; an episode in progress is saved first.

ROS: the buttons are on the robot stack's ROS network. ROS_DOMAIN_ID (100),
RMW_IMPLEMENTATION (cyclonedds), CYCLONEDDS_URI and ROS_NETWORK_INTERFACE
default to init_crispy.sh's values when unset; the window shows the domain.

Recorded: robot state and the agentview + in-hand colour streams only (no IR;
--cameras picks others). Episode layout is record/robot_recorder.py's, so
`python -m record.inspect_data <out>` reads it:

    <cam>.mp4          colour, H.264 CRF 18
    frames.npz         t, cam_ts_ms, cam_frame, stale, state_t, gripper,
                       gripper_width_mm, tcp_pos, tcp_quat_xyzw, joint_values,
                       ft_wrench, plus fingertip_pos, fingertip_quat_xyzw,
                       action_gripper (held gripper command) and pilot_buttons
                       (the 7 button states: up left right down check cross circle).
                       gripper and action_gripper are both 1 = open, 0 = closed.
    rollout.json       settings, devices, counts
  and once per task folder in <out>/meta/: camera_config.yaml, camera_info.yaml,
  device_calibration.json, robot_config.json, impedance.yaml.

Every frame of the first camera (the clock) is written by default, so frames
are evenly spaced; --joint-threshold > 0 skips frames where the arm is still.

Rate warnings: while recording, the window flashes LOW RATE (and the log says
why, every 5 s) when, over the last 2 s, the rate is below --min-rate (0.9) x
the camera fps, a clock-camera frame was missed, a bundle was dropped because
the disk could not keep up, or the robot state was read more than
--max-lag-ms (150) after the frame. Each episode's rollout.json gets a "rate"
summary (effective_hz, camera_frames_missed, coverage, bundles_dropped_disk,
state_lag_ms, ok, lacking) and a below-rate episode is flagged when saved.
"""

from __future__ import annotations

import os
from pathlib import Path

# The Franka driver (and so /franka/pilot_buttons) lives on the robot stack's
# ROS network: the defaults of init_crispy.sh, which start_all.sh sources. A
# plain shell has none of them and would join domain 0 and see no buttons.
# Must happen before anything imports rclpy; explicit settings still win.
ROS_ENV_DEFAULTS = {
    "ROS_DOMAIN_ID": "100",
    "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp",
    "ROS_NETWORK_INTERFACE": "enp4s0",
    "CYCLONEDDS_URI": str(Path(__file__).resolve().parent.parent / "config" / "cyclone_config.xml"),
}
for _k, _v in ROS_ENV_DEFAULTS.items():
    os.environ.setdefault(_k, _v)

import argparse
import json
import queue
import shutil
import socket
import threading
import time
from types import SimpleNamespace

import numpy as np

from deploy.rollout_video import next_rollout_dir, sanitize
from record.pedal_record import Episode, _vec
from record.robot_recorder import Bundler, MotionGate, ServerCamera, state_columns

REPO = Path(__file__).resolve().parent.parent
PILOT_TOPIC = "/franka/pilot_buttons"
# Index in Joy.buttons (scripts/pilot_buttons_viz.py)
PILOT_BUTTONS = ("up", "left", "right", "down", "check", "cross", "circle")
UP, LEFT, RIGHT, DOWN, CHECK, CROSS, CIRCLE = range(7)


class PilotEpisode(Episode):
    """A pedal-recorder episode plus fingertip pose, gripper command and buttons."""

    FIELDS = {"fingertip_pos": 3, "fingertip_quat_xyzw": 4, "pilot_buttons": len(PILOT_BUTTONS)}

    def __init__(self, d, cams, fps, args, info):
        super().__init__(d, cams, fps, args, info)
        for k in (*self.FIELDS, "action_gripper"):
            self.rows[k] = []

    def add(self, samples, stale, state, extra: dict | None = None) -> bool:
        if not super().add(samples, stale, state):
            return False
        extra = extra or {}
        for k, n in self.FIELDS.items():
            self.rows[k].append(_vec(extra.get(k), n))
        v = extra.get("action_gripper")
        self.rows["action_gripper"].append(np.nan if v is None else float(v))
        return True


class PilotButtons:
    """Subscribes to the Pilot buttons in a background thread. Rising edges go
    into `events` as button indices; `state` is the latest button vector."""

    def __init__(self, topic: str = PILOT_TOPIC, debounce: float = 0.25):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import Joy
        from std_msgs.msg import Bool

        if not rclpy.ok():
            rclpy.init()
        self._rclpy = rclpy
        self.events: queue.Queue[int] = queue.Queue()
        self.state = [0] * len(PILOT_BUTTONS)
        self.n_msgs = 0
        self.available = None
        self._last_edge = [0.0] * len(PILOT_BUTTONS)
        self._debounce = debounce
        self.node = rclpy.create_node("pilot_record")
        # Same QoS as scripts/pilot_buttons_viz.py, which is known to receive them.
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(Joy, topic, self._on_buttons, qos)
        self.node.create_subscription(Bool, f"{topic}/available",
                                      lambda m: setattr(self, "available", bool(m.data)), qos)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._spin, daemon=True, name="pilot-buttons")
        self._thread.start()

    def _spin(self):
        try:
            self._executor.spin()
        except Exception:
            pass                    # shutdown

    def _on_buttons(self, msg):
        new = [int(b) for b in msg.buttons][:len(PILOT_BUTTONS)]
        new += [0] * (len(PILOT_BUTTONS) - len(new))
        first = self.n_msgs == 0    # a latched message from before we started is not a press
        self.n_msgs += 1
        now = time.monotonic()
        for i, (old, cur) in enumerate(zip(self.state, new)):
            if cur and not old and not first and now - self._last_edge[i] >= self._debounce:
                self._last_edge[i] = now
                self.events.put(i)
        self.state = new

    def close(self):
        # Stop the context first so spin() returns, then join, then tear down:
        # a spin thread still alive at interpreter exit aborts the process.
        try:
            self._rclpy.try_shutdown()
            self._thread.join(timeout=2.0)
            self._executor.shutdown(timeout_sec=1.0)
            self.node.destroy_node()
        except Exception:
            pass


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="where episodes go (required)")
    p.add_argument("--title", default="episode", help="episode folder prefix: <out>/<title>_NNN")
    p.add_argument("--task", default="", help="task description stored in rollout.json")
    p.add_argument("--notes", default="")
    p.add_argument("--url", default="http://localhost:7000", help="robot server")
    p.add_argument("--cameras", nargs="+", default=None, metavar="CAM",
                   help="cameras to record, the first is the clock "
                        "(default: agentview and the server's in-hand camera)")
    p.add_argument("--camera-info", default=str(REPO / "config" / "camera_info.yaml"),
                   help="calibration file copied into the meta folder")
    p.add_argument("--topic", default=PILOT_TOPIC, help="Pilot buttons topic (sensor_msgs/Joy)")
    p.add_argument("--buttons-config", default=str(REPO / "config" / "pilot_buttons.json"),
                   help="Pilot button -> action mapping; edited from the window and saved here")
    p.add_argument("--joint-threshold", type=float, default=0.0, metavar="RAD",
                   help="write a frame only if some joint moved this far since the last written "
                        "one [rad]; 0 = write every frame (default)")
    p.add_argument("--gripper-threshold", type=float, default=0.01,
                   help="with --joint-threshold > 0: also write when the gripper changed this much")
    p.add_argument("--min-rate", type=float, default=0.9, metavar="FRAC",
                   help="warn when the recording rate falls below this fraction of the camera "
                        "fps (default 0.9), or any camera frame is missed or dropped")
    p.add_argument("--max-lag-ms", type=float, default=150.0,
                   help="warn when the robot state is read this long after the camera frame "
                        "(median over 2 s; default 150)")
    p.add_argument("--min-frames", type=int, default=16,
                   help="episodes with fewer frames are deleted")
    p.add_argument("--home", action="store_true", help="home the robot once at startup")
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--queue", type=int, default=45, help="frames buffered per camera writer")
    return p.parse_args(argv)


class RateMonitor:
    """Is the recording keeping up with the clock camera?

    Fed once per bundle the sampler fetched (before the motion gate, which
    skips frames on purpose): the clock camera's frame stamp, how many of its
    frame numbers were skipped since the previous bundle, the camera-to-state
    delay, and whether the writers had to drop the bundle (disk too slow).
    `problem()` names what is lacking over the last `window` seconds, or None."""

    def __init__(self, fps: float, min_frac: float = 0.9, max_lag_ms: float = 150.0,
                 window: float = 2.0):
        self.fps, self.min_frac, self.max_lag_ms, self.window = float(fps), min_frac, max_lag_ms, window
        self.reset()

    def reset(self):
        from collections import deque
        self.recent = deque()                   # (stamp, missed, lag_s, dropped)
        self.n = self.missed = self.dropped = 0
        self.lags: list[float] = []
        self.t_first = self.t_last = None

    def sample(self, stamp: float, missed: int = 0, lag_s: float = float("nan"), dropped: bool = False):
        self.n += 1
        self.missed += int(missed)
        self.dropped += int(dropped)
        if lag_s == lag_s:
            self.lags.append(lag_s)
        self.t_first = stamp if self.t_first is None else self.t_first
        self.t_last = stamp
        self.recent.append((stamp, int(missed), lag_s, bool(dropped)))
        while self.recent and self.recent[0][0] < stamp - self.window:
            self.recent.popleft()

    def live(self) -> dict:
        r = list(self.recent)
        span = r[-1][0] - r[0][0] if len(r) > 1 else 0.0
        lags = [x[2] for x in r if x[2] == x[2]]
        return {"hz": (len(r) - 1) / span if span > 0 else float("nan"), "span": span,
                "missed": sum(x[1] for x in r), "dropped": sum(x[3] for x in r),
                "lag_ms": 1000 * float(np.median(lags)) if lags else float("nan")}

    def problem(self) -> str | None:
        lv = self.live()
        if lv["span"] < 0.75 * self.window:     # too little to judge yet
            return None
        issues = []
        if lv["hz"] < self.min_frac * self.fps:
            issues.append(f"{lv['hz']:.1f} of {self.fps:g} Hz")
        if lv["missed"]:
            issues.append(f"{lv['missed']} camera frames missed")
        if lv["dropped"]:
            issues.append(f"{lv['dropped']} dropped (disk too slow)")
        if lv["lag_ms"] > self.max_lag_ms:
            issues.append(f"state {lv['lag_ms']:.0f} ms behind camera")
        return ", ".join(issues) or None

    def summary(self) -> dict:
        span = (self.t_last - self.t_first) if self.n > 1 else 0.0
        hz = (self.n - 1) / span if span > 0 else float("nan")
        lags = np.asarray(self.lags) * 1000
        out = {"camera_fps": self.fps, "bundles_fetched": self.n,
               "camera_frames_missed": self.missed, "bundles_dropped_disk": self.dropped,
               "effective_hz": round(hz, 3) if hz == hz else None,
               "coverage": round(self.n / (self.n + self.missed), 4) if self.n else None,
               "state_lag_ms": ({"median": round(float(np.median(lags)), 1),
                                 "p95": round(float(np.percentile(lags, 95)), 1),
                                 "max": round(float(lags.max()), 1)} if len(lags) else None),
               "min_rate_frac": self.min_frac, "max_lag_ms": self.max_lag_ms}
        lacking = []
        if hz == hz and hz < self.min_frac * self.fps:
            lacking.append(f"{hz:.1f} of {self.fps:g} Hz")
        if self.missed:
            lacking.append(f"{self.missed} camera frames missed ({100 * (1 - out['coverage']):.1f}%)")
        if self.dropped:
            lacking.append(f"{self.dropped} bundles dropped (disk too slow)")
        if len(lags) and float(np.median(lags)) > self.max_lag_ms:
            lacking.append(f"state {float(np.median(lags)):.0f} ms behind camera (median)")
        out["ok"] = not lacking
        out["lacking"] = lacking
        return out


class Recorder:
    """Episodes, gripper and homing. Every action runs on one worker thread
    (run_actions), in the order requested, so a blocking home never stalls
    the GUI and two actions never interleave."""

    def __init__(self, args, robot, cams, names, clock, fps, stroke_mm, ep_args, base_info,
                 extra_meta, buttons):
        self.args, self.robot, self.cams, self.names = args, robot, cams, names
        self.clock, self.fps, self.stroke_mm = clock, fps, stroke_mm
        self.ep_args, self.base_info, self.extra_meta = ep_args, base_info, extra_meta
        self.buttons = buttons
        self.out = Path(args.out).expanduser().resolve()
        self.title = sanitize(args.title)
        self.gate = MotionGate(args.joint_threshold, args.gripper_threshold)
        self.bundler = Bundler(cams)
        self.lock = threading.Lock()            # guards self.ep and the frames added to it
        self.ep = None
        self.stop = threading.Event()
        self.actions: queue.Queue[str] = queue.Queue()
        self.savers: list[threading.Thread] = []
        self.busy = None                        # "homing" while a home is in progress
        self.n_saved = 0
        self.rate = RateMonitor(fps, args.min_rate, args.max_lag_ms)
        self.rate_problem: str | None = None    # live, while recording
        self.last_rate: dict | None = None      # summary of the last saved episode
        self._rate_logged = 0.0
        self.last_saved = None
        self.log_lines: list[str] = []
        self.n_logged = 0                       # total lines ever logged (the GUI's refresh cue)
        # Held gripper command, 1 = open. Starts from what the gripper reads now.
        g0 = robot.get_state().gripper_value
        self.gripper_cmd = 1.0 if g0 is None or float(g0) < 0.5 else 0.0

    # -- log --------------------------------------------------------------
    def log(self, msg: str):
        line = f"{time.strftime('%H:%M:%S')}  {msg}"
        print(line, flush=True)
        self.log_lines = (self.log_lines + [line])[-200:]
        self.n_logged += 1

    # -- threads ----------------------------------------------------------
    def start_threads(self):
        threading.Thread(target=self.sample_loop, daemon=True, name="sampler").start()
        threading.Thread(target=self.run_actions, daemon=True, name="actions").start()

    def request(self, action: str):
        if action and action != "none":
            self.actions.put(action)

    def run_actions(self):
        handlers = {"record": self.toggle_record, "gripper": self.toggle_gripper,
                    "home": self.go_home, "discard": lambda: self.stop_episode(discard=True),
                    "quit": self.stop.set}
        while not self.stop.is_set():
            try:
                a = self.actions.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                handlers[a]()
            except Exception as e:                       # an action must not kill the worker
                self.log(f"[{a}] failed: {type(e).__name__}: {e}")

    def sample_loop(self):
        from control.robot_client import RobotClient
        client = RobotClient(self.args.url, timeout=5.0)  # own HTTP session for this thread
        last_no, warned = None, 0.0
        while not self.stop.is_set():
            ep = self.ep
            if ep is None:
                last_no = None
                time.sleep(0.01)
                continue
            try:
                frames = client.get_frames(self.names, ir=[], wait_cam=self.clock, after=last_no,
                                           timeout=0.25)
                f0 = frames.get(self.clock)
                if f0 is None or f0["frame_no"] == last_no:
                    continue
                missed = max(0, f0["frame_no"] - last_no - 1) if last_no is not None else 0
                last_no = f0["frame_no"]
                state = client.get_state()
                lag = time.time() - f0["stamp"] if f0.get("stamp") is not None else float("nan")
                if not -0.05 < lag < 10.0:      # stamp is not on this host's clock: no lag check
                    lag = float("nan")
            except Exception as e:
                if time.time() - warned > 2.0:
                    warned = time.time()
                    self.log(f"[recorder] could not read frames/state: {type(e).__name__}: {e}")
                time.sleep(0.05)
                continue
            tip = state.fingertip_pose
            extra = {"fingertip_pos": tip.position, "fingertip_quat_xyzw": tip.orientation.as_quat(),
                     "action_gripper": self.gripper_cmd, "pilot_buttons": list(self.buttons.state)}
            with self.lock:
                if self.ep is not ep:
                    continue
                dropped = False
                if self.gate.accept(state.joint_values, state.gripper_value, self.gripper_cmd):
                    samples, stale = self.bundler.bundle(frames)
                    dropped = not ep.add(samples, stale, state_columns(state, self.stroke_mm), extra)
                self.rate.sample(f0.get("stamp") or time.time(), missed, lag, dropped)
            self._check_rate()

    def _check_rate(self):
        """Live warning: kept in rate_problem for the window, logged every 5 s."""
        self.rate_problem = self.rate.problem()
        if self.rate_problem and time.time() - self._rate_logged > 5.0:
            self._rate_logged = time.time()
            self.log(f"[RATE WARNING] {self.rate_problem}")

    # -- actions ----------------------------------------------------------
    def start_episode(self):
        d = next_rollout_dir(self.out, self.title)
        try:
            m = self.robot.marks()
            if any(m.get("marks", {}).values()):
                self.extra_meta["marks.json"] = json.dumps(m, indent=1, sort_keys=True) + "\n"
            else:
                self.extra_meta.pop("marks.json", None)
        except Exception:
            pass
        with self.lock:
            self.gate.reset()
            self.bundler.reset()
            self.rate.reset()
            self.rate_problem = None
            self.ep = PilotEpisode(d, self.cams, self.fps, self.ep_args, self.base_info)
        self.log(f"[start] recording {d.name}")

    def _finish(self, ep, discard, stats, rate):
        ep.info["motion_gate"] = stats
        ep.info["rate"] = rate
        ep.finish("discarded" if discard else "saved")
        n = ep.n_frames
        if discard or n < self.args.min_frames:
            shutil.rmtree(ep.dir, ignore_errors=True)
            why = "discarded" if discard else f"dropped: only {n} frames (min {self.args.min_frames})"
            self.log(f"[{why}] {ep.dir.name}")
        else:
            extra = f", {ep.dropped} bundles dropped (disk too slow)" if ep.dropped else ""
            self.n_saved += 1
            hz = f", {rate['effective_hz']:.1f} Hz" if rate.get("effective_hz") else ""
            self.last_saved = f"{ep.dir.name}  ({n} frames, {n / self.fps:.1f}s{hz}{extra})"
            self.last_rate = rate
            self.log(f"[saved] {self.last_saved}")
            if not rate["ok"]:
                self.log(f"[RATE WARNING] {ep.dir.name} was recorded below rate: "
                         f"{'; '.join(rate['lacking'])}")

    def stop_episode(self, discard=False):
        with self.lock:
            ep, self.ep = self.ep, None
            stats = self.gate.stats()
            rate = self.rate.summary()
            self.rate_problem = None
        if ep is None:
            if discard:
                self.log("[discard] nothing is recording")
            return
        self.log(f"[{'discard' if discard else 'stop'}] {ep.dir.name}")
        t = threading.Thread(target=self._finish, args=(ep, discard, stats, rate), name="saver")
        t.start()
        self.savers.append(t)

    def saving(self) -> int:
        self.savers = [t for t in self.savers if t.is_alive()]
        return len(self.savers)

    def toggle_record(self):
        if self.ep is None:
            self.start_episode()
        else:
            self.stop_episode()

    def toggle_gripper(self):
        v = 0.0 if self.gripper_cmd >= 0.5 else 1.0
        r = self.robot.set_gripper(v)
        if r.get("applied") is False:
            self.log(f"[gripper] ignored by the server ({'takeover' if r.get('takeover') else 'paused'})")
            return
        self.gripper_cmd = v
        self.log(f"[gripper] {'open' if v else 'close'}")

    def go_home(self):
        """Blocking. Saves a running episode first; the server opens the
        gripper as part of homing, so the held command becomes open."""
        if self.ep is not None:
            self.stop_episode()
        self.busy = "homing"
        self.log("[home] homing...")
        try:
            self.robot.home()
        except Exception as e:
            self.log(f"[home failed] {e} -- see the server log; press home again to retry")
            return
        finally:
            self.busy = None
            # Requests made while the arm was moving are stale: drop them.
            while not self.actions.empty():
                self.actions.get_nowait()
        self.gripper_cmd = 1.0
        self.log("[home] done")


ACTIONS = {"none": "— (nothing)", "record": "Start / stop recording", "gripper": "Toggle gripper",
           "home": "Home robot", "discard": "Discard current episode"}
DEFAULT_MAPPING = {"circle": "record", "down": "gripper", "up": "home"}


def load_mapping(path: Path) -> dict[str, str]:
    m = dict(DEFAULT_MAPPING)
    try:
        m.update(json.loads(path.read_text()))
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"[buttons] could not read {path} ({e}); using the defaults")
    return {b: (m.get(b) if m.get(b) in ACTIONS else "none") for b in PILOT_BUTTONS}


# Dark "game pad" palette
BG, PANEL, EDGE, DIM, TEXT = "#0d1016", "#161a23", "#2a3140", "#5f6880", "#e8ebf2"
KNOB = "#222734"
ACTION_COLORS = {"record": "#ff4d5e", "gripper": "#2ed3c6", "home": "#ffb020",
                 "discard": "#a0a8ba", "none": "#3a4150"}
ACTION_SHORT = {"none": "—", "record": "REC", "gripper": "GRIP", "home": "HOME", "discard": "DISCARD"}
GREEN, RED, AMBER, VIOLET = "#3ddc84", "#ff4d5e", "#ffb020", "#a77bff"
FONT_DIRS = (Path(__import__("sys").prefix) / "fonts", Path("/usr/share/fonts/truetype/ubuntu"))
FONT_FILES = {"regular": "Ubuntu-R.ttf", "medium": "Ubuntu-M.ttf", "bold": "Ubuntu-B.ttf",
              "mono": "UbuntuMono-R.ttf"}


def _mix(c1: str, c2: str, t: float) -> str:
    """Blend two #rrggbb colours: t = 0 -> c1, 1 -> c2."""
    a = [int(c1[k:k + 2], 16) for k in (1, 3, 5)]
    b = [int(c2[k:k + 2], 16) for k in (1, 3, 5)]
    t = min(max(t, 0.0), 1.0)
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


class RecorderGUI:
    """pygame status pad: a big record orb, the Pilot buttons as lit circles
    laid out like the pad on the arm (click one to remap it), status dots,
    round action buttons and the log. Drawn at 2x and smooth-scaled down, so
    every circle and glyph is anti-aliased."""

    W, H, S, FPS = 1000, 600, 2, 30
    PAD = {UP: (175, 368, 30), DOWN: (175, 508, 30), LEFT: (105, 438, 30), RIGHT: (245, 438, 30),
           CHECK: (390, 438, 36), CROSS: (490, 438, 36), CIRCLE: (590, 438, 36)}
    ORB = (140, 145, 72)

    def __init__(self, rec: Recorder, mapping: dict[str, str], mapping_path: Path, header: dict):
        import os
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import warnings
        warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
        import pygame

        self.pg, self.rec, self.mapping, self.mapping_path = pygame, rec, mapping, mapping_path
        self.header = header
        self.t0 = time.time()
        self.on_frame = None                 # test hook: called with the window surface
        pygame.init()
        pygame.display.set_caption("Pilot recorder")
        self.screen = pygame.display.set_mode((self.W, self.H))
        self.canvas = pygame.Surface((self.W * self.S, self.H * self.S))
        self.clock = pygame.time.Clock()
        self._fonts: dict = {}
        self.popup = None                    # open remap menu: {"button": i, "x", "y", "items": [...]}
        self.hover = None
        self.clickables: list = []           # (kind, value, x, y, r) rebuilt every frame

    # -- drawing primitives (logical coords; drawn at S x) ---------------------
    def font(self, kind: str, size: int):
        key = (kind, size)
        if key not in self._fonts:
            f = None
            for d in FONT_DIRS:
                p = d / FONT_FILES[kind]
                if p.is_file():
                    f = self.pg.font.Font(str(p), size * self.S)
                    break
            self._fonts[key] = f or self.pg.font.Font(None, int(size * self.S * 1.3))
        return self._fonts[key]

    def col(self, c):
        return self.pg.Color(c)

    def circle(self, c, x, y, r, width=0):
        S = self.S
        self.pg.draw.circle(self.canvas, self.col(c), (round(x * S), round(y * S)), round(r * S),
                            round(width * S) if width else 0)

    def rrect(self, x, y, w, h, r, c, width=0):
        S = self.S
        self.pg.draw.rect(self.canvas, self.col(c), (x * S, y * S, w * S, h * S),
                          round(width * S) if width else 0, border_radius=round(r * S))

    def line(self, c, pts, w):
        S = self.S
        pts = [(round(px * S), round(py * S)) for px, py in pts]
        self.pg.draw.lines(self.canvas, self.col(c), False, pts, round(w * S))
        for p in (pts[0], pts[-1]):                       # round caps
            self.pg.draw.circle(self.canvas, self.col(c), p, round(w * S / 2))
        for p in pts[1:-1]:
            self.pg.draw.circle(self.canvas, self.col(c), p, round(w * S / 2))

    def poly(self, c, pts):
        S = self.S
        self.pg.draw.polygon(self.canvas, self.col(c), [(round(px * S), round(py * S)) for px, py in pts])

    def text(self, s, x, y, size=12, c=TEXT, kind="regular", anchor="w", spacing=0):
        f = self.font(kind, size)
        if spacing:
            s = (" " * spacing).join(s) if False else s
        img = f.render(str(s), True, self.col(c))
        w, h = img.get_size()
        S = self.S
        px, py = x * S, y * S
        if anchor[0] == "c" or anchor == "c":
            px -= w / 2
        if "e" in anchor:
            px -= w
        if anchor in ("w", "e", "c"):
            py -= h / 2
        elif anchor.startswith("s"):
            py -= h
        self.canvas.blit(img, (round(px), round(py)))
        return w / S

    def text_width(self, s, size, kind="regular"):
        return self.font(kind, size).size(str(s))[0] / self.S

    # -- glyphs ----------------------------------------------------------------
    def glyph(self, i, x, y, r, c):
        s = r * 0.42
        if i in (UP, DOWN, LEFT, RIGHT):
            dx, dy = {UP: (0, -1), DOWN: (0, 1), LEFT: (-1, 0), RIGHT: (1, 0)}[i]
            px, py = -dy, dx
            self.poly(c, [(x + dx * s, y + dy * s), (x - dx * s * .6 + px * s, y - dy * s * .6 + py * s),
                          (x - dx * s * .6 - px * s, y - dy * s * .6 - py * s)])
        elif i == CHECK:
            self.line(c, [(x - s, y), (x - s * .2, y + s * .8), (x + s, y - s * .7)], 5)
        elif i == CROSS:
            self.line(c, [(x - s, y - s), (x + s, y + s)], 5)
            self.line(c, [(x - s, y + s), (x + s, y - s)], 5)
        else:
            self.circle(c, x, y, s, 5)

    # -- mapping ---------------------------------------------------------------
    def _set_mapping(self, button: str, action: str):
        self.mapping[button] = action
        try:
            self.mapping_path.parent.mkdir(parents=True, exist_ok=True)
            self.mapping_path.write_text(json.dumps(self.mapping, indent=2) + "\n")
            self.rec.log(f"[buttons] {button.upper()} -> {ACTIONS[action]}")
        except OSError as e:
            self.rec.log(f"[buttons] could not save {self.mapping_path}: {e}")

    def _open_popup(self, i):
        x, y, r = self.PAD[i]
        w, h = 250, 44 + 34 * len(ACTIONS)
        px = min(max(x - w / 2, 24), 656 - w)
        py = y - r - 12 - h if y - r - 12 - h > 24 else y + r + 12
        self.popup = {"button": i, "x": px, "y": py, "w": w, "h": h}

    # -- events ----------------------------------------------------------------
    def handle(self, ev):
        pg = self.pg
        if ev.type == pg.QUIT:
            self.rec.request("quit")
        elif ev.type == pg.MOUSEMOTION:
            self.hover = ev.pos
        elif ev.type == pg.MOUSEBUTTONDOWN and ev.button == 1:
            mx, my = ev.pos
            if self.popup is not None:
                p = self.popup
                if p["x"] <= mx <= p["x"] + p["w"] and p["y"] <= my <= p["y"] + p["h"]:
                    k = int((my - p["y"] - 40) // 34)
                    if 0 <= k < len(ACTIONS):
                        self._set_mapping(PILOT_BUTTONS[p["button"]], list(ACTIONS)[k])
                    else:
                        return
                self.popup = None
                return
            for kind, value, x, y, r in self.clickables:
                if (mx - x) ** 2 + (my - y) ** 2 <= r * r:
                    if kind == "pad":
                        self._open_popup(value)
                    else:
                        self.rec.request(value)
                    return
        elif ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE:
            self.popup = None

    # -- one frame -------------------------------------------------------------
    def frame(self):
        import math
        rec, b = self.rec, self.rec.buttons
        now = time.time()
        phase = (math.sin(now * 4.0) + 1) / 2              # 0..1 pulse
        try:                                              # Pilot presses -> actions, current mapping
            while True:
                rec.request(self.mapping[PILOT_BUTTONS[b.events.get_nowait()]])
        except queue.Empty:
            pass
        self.clickables = []
        hx, hy = self.hover or (-1, -1)
        hovered = lambda x, y, r: self.popup is None and (hx - x) ** 2 + (hy - y) ** 2 <= r * r

        self.canvas.fill(self.col(BG))
        self.rrect(20, 20, 640, 252, 24, PANEL)
        self.rrect(20, 290, 640, 290, 24, PANEL)
        self.rrect(680, 20, 300, 560, 24, PANEL)

        # ---- record orb + readout
        ep = rec.ep
        mode = ("quit" if rec.stop.is_set() else "homing" if rec.busy == "homing"
                else "rec" if ep is not None else "idle")
        ox, oy, orr = self.ORB
        mc = {"rec": RED, "homing": AMBER, "idle": KNOB, "quit": "#3a4150"}[mode]
        if mode == "rec":
            for k in range(4, 0, -1):
                self.circle(_mix(PANEL, RED, (0.12 + 0.1 * phase) * (5 - k) / 4), ox, oy, orr + 6 + k * 6)
        if mode == "homing":                               # spinning arcs, drawn as dot chains
            a0 = now * 5.0
            for start, length, c in ((a0, 1.9, AMBER), (a0 + 2.6, 0.8, _mix(PANEL, AMBER, .35))):
                for k in range(int(length * 40) + 1):
                    a = start + k / 40
                    self.circle(c, ox + (orr + 14) * math.cos(a), oy + (orr + 14) * math.sin(a), 3)
        ring = EDGE if mode == "idle" else _mix(mc, "#ffffff", .3)
        self.circle(ring, ox, oy, orr + 4)
        self.circle(mc, ox, oy, orr)
        self.circle(_mix(mc, "#ffffff", .08), ox, oy - 4, orr - 10)      # soft highlight
        self.circle(mc, ox, oy + 2, orr - 12)
        if mode == "rec":
            self.circle("#ffffff", ox, oy - 16, 9 + 2 * phase)
            self.text("REC", ox, oy + 14, 22, "#ffffff", "bold", "c")
        else:
            self.text({"idle": "IDLE", "homing": "HOMING", "quit": "SAVING"}[mode], ox, oy, 20,
                      DIM if mode == "idle" else "#1a1206" if mode == "homing" else TEXT, "bold", "c")

        if mode == "rec":
            el = now - ep.t_start
            self.text(ep.dir.name, 250, 52, 18, TEXT, "medium")
            self.text(f"{int(el // 60):02d}:{el % 60:04.1f}", 248, 104, 48, TEXT, "bold")
            lv = rec.rate.live()
            hz = f"  ·  {lv['hz']:.1f} Hz" if lv["hz"] == lv["hz"] else ""
            sub = f"{ep.n_frames} frames{hz}" + (f"  ·  {ep.dropped} dropped" if ep.dropped else "")
            self.text(sub, 250, 150, 13, DIM)
        else:
            keys = [k.upper() for k, a in self.mapping.items() if a == "record"]
            title = {"idle": "Ready", "homing": "Homing …", "quit": "Finishing files …"}[mode]
            self.text(title, 250, 52, 18, TEXT, "medium")
            self.text("00:00.0", 248, 104, 48, EDGE, "bold")
            n = rec.saving()
            sub = (f"saving {n} episode(s) …" if n else
                   f"press {' / '.join(keys) or 'REC'} to start")
            self.text(sub, 250, 150, 13, DIM)

        # ---- status chips (2 x 2)
        if b.n_msgs:
            ok = b.available is not False
            pilot = ("live" if ok else "not available", GREEN if ok else RED)
        else:
            late = now - self.t0 > 3.0
            pilot = ("no messages" if late else "waiting …",
                     RED if late else _mix(PANEL, AMBER, .3 + .7 * phase))
        g_open = rec.gripper_cmd >= 0.5
        ctrl = self.header.get("Controller", "?")
        chips = (("PILOT", *pilot), ("GRIPPER", "open" if g_open else "closed", "#2ed3c6" if g_open else VIOLET),
                 ("CONTROLLER", ctrl.split()[0], RED if "expected" in ctrl else GREEN),
                 self._rate_chip(mode, phase))
        for k, (lab, val, c) in enumerate(chips):
            x, y = 250 + (k % 2) * 200, 204 + (k // 2) * 36
            self.circle(_mix(PANEL, c, .25), x + 8, y + 8, 11)
            self.circle(c, x + 8, y + 8, 6.5)
            self.text(lab, x + 26, y - 2, 9, DIM, "bold", "nw")
            self.text(val, x + 26, y + 10, 13, TEXT, "medium", "nw")
        if mode == "rec" and rec.rate_problem:            # flashing warning, top right
            msg = f"LOW RATE · {rec.rate_problem}"
            while self.text_width(msg, 11, "bold") > 360:
                msg = msg[:-2] + "…"
            w = self.text_width(msg, 11, "bold") + 44
            x0, y0 = 244, 163
            self.rrect(x0, y0, w, 26, 13, _mix(PANEL, RED, .25 + .35 * phase))
            self.rrect(x0, y0, w, 26, 13, RED, 1.5)
            self.poly(RED if phase < .5 else "#ffffff", [(x0 + 18, y0 + 6), (x0 + 25, y0 + 20), (x0 + 11, y0 + 20)])
            self.text(msg, x0 + 34, y0 + 13, 11, "#ffffff", "bold", "w")

        # ---- Pilot pad
        self.text("PILOT PAD", 44, 314, 10, DIM, "bold", "w")
        self.text("click a button to remap", 636, 314, 10, DIM, "regular", "e")
        self.circle(EDGE, 175, 438, 112)
        self.circle("#12151c", 175, 438, 110)
        for i, (x, y, r) in self.PAD.items():
            a = self.mapping[PILOT_BUTTONS[i]]
            acol = ACTION_COLORS[a] if a != "none" else "#8a93a6"
            pressed = bool(b.state[i]) if i < len(b.state) else False
            hov = hovered(x, y, r)
            if pressed:
                for k in range(3, 0, -1):
                    self.circle(_mix(PANEL, acol, 0.18 * (4 - k)), x, y, r + 4 + k * 5)
            self.circle(acol if (a != "none" or pressed) else EDGE, x, y, r + (3 if pressed else 2))
            fill = acol if pressed else _mix(KNOB, "#ffffff", .06) if hov else KNOB
            self.circle(fill, x, y, r)
            self.glyph(i, x, y, r, "#0d1016" if pressed else (acol if a != "none" else DIM))
            if i == UP:
                ly = y - r - 16
            else:
                ly = y + r + 16
            self.text(ACTION_SHORT[a], x, ly, 10, acol if a != "none" else DIM, "bold", "c")
            self.clickables.append(("pad", i, x, y, r))

        # ---- right column: session + log
        y = 44
        self.text("SESSION", 704, y, 10, DIM, "bold", "w")
        y += 22
        for k, v in self.header.items():
            self.text(k.upper(), 704, y, 9, DIM, "bold", "w")
            y += 15
            for ln in self._wrap(str(v), 250, 12, "regular")[:3]:
                self.text(ln, 704, y, 12, TEXT, "regular", "w")
                y += 17
            y += 6
        self.text("SAVED THIS SESSION", 704, y, 9, DIM, "bold", "w")
        y += 15
        self.text(f"{rec.n_saved} episode{'s' if rec.n_saved != 1 else ''}", 704, y, 12, TEXT, "regular", "w")
        y += 23
        if rec.last_saved:
            ok = rec.last_rate is None or rec.last_rate.get("ok", True)
            self.text("LAST SAVED" + ("" if ok else "  ·  BELOW RATE"), 704, y, 9,
                      DIM if ok else RED, "bold", "w")
            y += 15
            for ln in self._wrap(rec.last_saved, 250, 12, "regular")[:2]:
                self.text(ln, 704, y, 12, GREEN if ok else AMBER, "regular", "w")
                y += 17
            if not ok:
                for ln in self._wrap("; ".join(rec.last_rate["lacking"]), 250, 11, "regular")[:2]:
                    self.text(ln, 704, y, 11, RED, "regular", "w")
                    y += 16
            y += 6
        y += 6
        self.pg.draw.line(self.canvas, self.col(EDGE), (704 * self.S, y * self.S), (956 * self.S, y * self.S), self.S)
        y += 18
        self.text("LOG", 704, y, 10, DIM, "bold", "w")
        lines = []
        for ln in rec.log_lines[-40:]:
            lines += self._wrap(ln, 258, 11, "mono")
        room = int((560 - (y + 16)) // 15)
        yy = y + 18
        for ln in lines[-room:]:
            c = (RED if ("fail" in ln or "could not" in ln or "dropped" in ln) else
                 GREEN if "[saved]" in ln else AMBER if "[home" in ln else "#aab2c3")
            self.text(ln, 704, yy, 11, c, "mono", "w")
            yy += 15

        # ---- remap popup
        if self.popup is not None:
            p = self.popup
            i = p["button"]
            cur = self.mapping[PILOT_BUTTONS[i]]
            self.rrect(p["x"] + 4, p["y"] + 6, p["w"], p["h"], 16, "#05070a")
            self.rrect(p["x"], p["y"], p["w"], p["h"], 16, "#1d2230")
            self.rrect(p["x"], p["y"], p["w"], p["h"], 16, EDGE, 1.5)
            self.text(f"{PILOT_BUTTONS[i].upper()} button does …", p["x"] + 18, p["y"] + 22, 11, DIM, "bold", "w")
            for k, (a, label) in enumerate(ACTIONS.items()):
                ry = p["y"] + 40 + k * 34
                c = ACTION_COLORS[a] if a != "none" else DIM
                if p["x"] <= hx <= p["x"] + p["w"] and ry <= hy < ry + 34:
                    self.rrect(p["x"] + 6, ry + 2, p["w"] - 12, 30, 10, _mix("#1d2230", c, .22))
                self.circle(c, p["x"] + 28, ry + 17, 7 if a == cur else 5)
                if a == cur:
                    self.circle(c, p["x"] + 28, ry + 17, 11, 2)
                self.text(label, p["x"] + 48, ry + 17, 13, TEXT if a == cur else "#b8bfcc",
                          "medium" if a == cur else "regular", "w")

        # cursor
        over = self.popup is not None or any((hx - x) ** 2 + (hy - y) ** 2 <= r * r
                                             for _, _, x, y, r in self.clickables)
        try:
            self.pg.mouse.set_cursor(self.pg.SYSTEM_CURSOR_HAND if over else self.pg.SYSTEM_CURSOR_ARROW)
        except Exception:
            pass
        self.pg.transform.smoothscale(self.canvas, (self.W, self.H), self.screen)
        self.pg.display.flip()
        if self.on_frame is not None:
            self.on_frame(self.screen)

    def _rate_chip(self, mode, phase):
        rec = self.rec
        if mode != "rec":
            lr = rec.last_rate
            if lr and lr.get("effective_hz"):
                return ("RATE (last)", f"{lr['effective_hz']:.1f} / {rec.rate.fps:g} Hz",
                        GREEN if lr["ok"] else AMBER)
            return ("RATE", f"— / {rec.rate.fps:g} Hz", DIM)
        lv = rec.rate.live()
        if lv["hz"] != lv["hz"]:
            return ("RATE", f"… / {rec.rate.fps:g} Hz", DIM)
        c = (_mix(PANEL, RED, .4 + .6 * phase) if rec.rate_problem else GREEN)
        return ("RATE", f"{lv['hz']:.1f} / {rec.rate.fps:g} Hz", c)

    def _wrap(self, s: str, width: float, size: int, kind: str) -> list[str]:
        out, cur = [], ""
        for word in s.split(" "):
            t = word if not cur else cur + " " + word
            if self.text_width(t, size, kind) <= width:
                cur = t
                continue
            if cur:
                out.append(cur)
            while self.text_width(word, size, kind) > width:     # hard-break long paths
                k = len(word)
                while k > 1 and self.text_width(word[:k], size, kind) > width:
                    k -= 1
                out.append(word[:k])
                word = word[k:]
            cur = word
        if cur:
            out.append(cur)
        return out or [""]

    def run(self):
        rec = self.rec
        while True:
            for ev in self.pg.event.get():
                self.handle(ev)
            self.frame()
            if rec.stop.is_set():
                # Close the episode, then keep the window up until the files are written.
                if rec.ep is not None:
                    rec.stop_episode()
                if rec.saving() == 0:
                    break
            self.clock.tick(self.FPS)
        self.pg.quit()


def main():
    args = parse_args()
    import os
    import signal
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        raise SystemExit("record.pilot_record needs a display for its window (no DISPLAY set)")
    from control.robot_client import RobotClient
    from record.recorder import _git_commit

    robot = RobotClient(args.url)
    try:
        cam_info = robot.cameras_info()
        robot_cfg = robot.robot_config()
    except Exception as e:
        raise SystemExit(f"the robot server at {args.url} is not reachable or too old ({e}).\n"
                         f"  ./scripts/start_all.sh --config candy_sort_fci_programming")
    available = list(cam_info.get("names") or [])
    inhand = cam_info.get("inhand_camera")
    names = args.cameras or ["agentview", inhand or "inhand"]
    missing = [n for n in names if n not in available]
    if missing:
        raise SystemExit(f"cameras {missing} are not on the server (it has {available}); "
                         f"pick with --cameras")
    cams = [ServerCamera(n, cam_info["cameras"][n], record_ir=False) for n in names]
    clock, fps = names[0], float(cams[0].cfg.fps)

    robot_cfg.pop("ok", None)
    controller = robot_cfg.get("controller")
    stroke_mm = float(robot_cfg.get("gripper_stroke_mm") or 85.0)
    impedance_text = (robot_cfg.get("impedance") or {}).pop("text", None)
    extra_meta = {"robot_config.json": json.dumps(robot_cfg, indent=2, sort_keys=True) + "\n"}
    if impedance_text:
        extra_meta["impedance.yaml"] = impedance_text

    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    title = sanitize(args.title)
    ep_args = SimpleNamespace(crf=args.crf, queue=args.queue, config=cam_info.get("config_path"),
                              camera_info=args.camera_info, extra_meta=extra_meta)
    base_info = {
        "title": title, "kind": "kinesthetic_recording", "recorder": "record/pilot_record.py",
        "task": args.task, "notes": args.notes, "config": cam_info.get("config_path"),
        "robot_url": args.url, "host": socket.gethostname(), "git_commit": _git_commit(),
        "inhand_camera": inhand, "clock_camera": clock, "ir_cameras": [],
        "gripper_one_is": "open",
        "gripper_convention": "gripper (measured) and action_gripper (held command) are both "
                              "1 = open, 0 = closed. gripper = 1 - the robot server's gripper_value",
        "pilot_buttons_order": list(PILOT_BUTTONS),
        "tcp_frame": "robot end-effector frame; fingertip_* in the fingertip frame",
        "compliance": robot_cfg.get("compliance"), "home_config": robot_cfg.get("home_config"),
        "server_task": robot_cfg.get("task"),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }

    mapping_path = Path(args.buttons_config).expanduser().resolve()
    mapping = load_mapping(mapping_path)
    buttons = PilotButtons(args.topic)
    rec = Recorder(args, robot, cams, names, clock, fps, stroke_mm, ep_args, base_info,
                   extra_meta, buttons)

    signal.signal(signal.SIGINT, lambda *_: rec.request("quit") or rec.stop.set())

    ctrl_note = "" if controller in (None, "fci_programming") else "  (expected fci_programming!)"
    header = {"Controller": f"{controller}{ctrl_note}",
              "Cameras": f"{', '.join(names)} @ {fps:g} fps (clock {clock}), colour only",
              "Episodes": f"{out}/{title}_NNN",
              "Task": args.task or "—",
              "ROS": f"domain {os.environ['ROS_DOMAIN_ID']} · {os.environ['RMW_IMPLEMENTATION']} · {args.topic}"}
    rec.log(f"controller {controller}{ctrl_note}; cameras {names}; episodes -> {out}/{title}_NNN")
    rec.log(f"ROS domain {os.environ['ROS_DOMAIN_ID']}, {os.environ['RMW_IMPLEMENTATION']}, "
            f"listening on {args.topic}")
    gui = RecorderGUI(rec, mapping, mapping_path, header)
    rec.start_threads()
    if args.home:
        rec.request("home")
    try:
        gui.run()
    finally:
        rec.stop.set()
        rec.stop_episode()
        for t in rec.savers:
            t.join()
        buttons.close()


if __name__ == "__main__":
    main()
