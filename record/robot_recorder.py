"""Spacemouse teleop recorder for robot episodes, in the pedal recorder's layout.

    ./scripts/start_all.sh --controller teleop
    python -m record.robot_recorder --out <dir> [--title demo] [--task ...] [--home]

This process is the spacemouse teleop process (as record/recorder.py is). The
cameras stay with the robot server: every frame bundle is one GET /frames,
which returns each camera's colour and IR pair from a single frameset.

Episode layout (<out>/<title>_NNN/) is record/pedal_record.py's, so
`python -m record.inspect_data <out>` and anything written for the human
recordings reads it:

    <cam>.mp4               colour, H.264 CRF 18, every camera (in-hand included)
    <cam>_ir_left.mkv       IR imager 1, 8-bit, lossless FFV1 -- the cameras in
    <cam>_ir_right.mkv      --ir-cameras: by default every camera streaming IR
                            except the in-hand one, i.e. the three D455s
    frames.npz              row i = frame i of every file. The pedal recorder's
                            columns (t, cam_ts_ms, cam_frame, stale, state_t,
                            gripper, gripper_width_mm, tcp_pos, tcp_quat_xyzw,
                            joint_values, ft_wrench) plus the robot-only ones:
                            fingertip_pos, fingertip_quat_xyzw, and the command
                            in force at that frame -- action_fingertip_pos,
                            action_fingertip_quat_xyzw, action_gripper (held
                            command), action_delta,
                            spacemouse_motion, spacemouse_button, action_t,
                            action_joint_position (NaN in cartesian space).
                            gripper and action_gripper are both 1 = open,
                            0 = closed (gripper = 1 - the server's reading)
    rollout.json            settings, devices, counts, teleop tuning, motion gate

Configuration is stored once per task folder, in <out>/meta/ (named by
"meta_dir" in each rollout.json). A session whose configuration differs from
what is already there writes <out>/meta_002/, ... instead of overwriting:

    camera_config.yaml      copy of the cameras config the server was started with
    camera_info.yaml        copy of the --camera-info calibration
    device_calibration.json each device's factory intrinsics / extrinsics
    robot_config.json       the server's control space, impedance profile and
                            its parameters as loaded, home pose, gripper stroke
    impedance.yaml          the impedance parameter file as the server loaded it
    teleop.json             spacemouse tuning and control rate

Frames are bundled on the first camera's clock: one bundle per frame it
delivers, each other camera contributing its newest frame (repeated and marked
stale if it has nothing new).

Motion gate: while recording, a bundle is written only if the arm moved: some
joint is at least --joint-threshold rad from where it was in the last WRITTEN
bundle (so slow motion still accumulates past the threshold). It is also
written when the gripper moved (--gripper-threshold) or the held gripper
command flipped, because a grasp with the arm still changes no arm joint. The
first bundle of an episode is always written; --joint-threshold 0 writes all.
So frames are NOT evenly spaced in time: `t` in frames.npz is the real time of
each frame, while the videos play at the camera rate with the pauses cut out.

Keys (global, like record/recorder.py -- they fire whichever window has focus):

    r   start; again: stop+save, home the robot, then start the next episode
        (--no-auto-resume: wait for r; --no-home-on-stop: no homing, no resume)
        The next episode starts --home-wait seconds (5.5) after the home
        command was sent, and takes no camera frame captured before then.
    f   stop and discard the current episode; the robot stays where it is and
        nothing is recorded until the next r
    h   re-home and re-anchor    q   quit (an episode in progress is saved)
"""

from __future__ import annotations

import argparse
import json
import queue
import shutil
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from deploy.rollout_video import next_rollout_dir, sanitize
from record.pedal_record import CamCfg, Episode, Sample, _vec

REPO = Path(__file__).resolve().parent.parent
# name -> width, NaN-filled when the value is missing
ROBOT_FIELDS = {"fingertip_pos": 3, "fingertip_quat_xyzw": 4, "action_fingertip_pos": 3,
                "action_fingertip_quat_xyzw": 4, "action_delta": 6, "spacemouse_motion": 6,
                "action_joint_position": 7}
ROBOT_SCALARS = ("action_gripper", "spacemouse_button", "action_t")


class MotionGate:
    """Decides, sample by sample, whether the robot moved enough to keep it."""

    def __init__(self, joint_threshold: float, gripper_threshold: float):
        self.joint_threshold = float(joint_threshold)
        self.gripper_threshold = float(gripper_threshold)
        self.reset()

    def reset(self):
        self._q = self._gripper = self._command = None
        self.sampled = self.written = 0

    def accept(self, q, gripper=None, command=None) -> bool:
        """True if this sample should be written. q: joint positions [rad];
        gripper: measured gripper value; command: held gripper command."""
        self.sampled += 1
        q = np.asarray(q, dtype=np.float64).ravel()
        moved = (self._q is None
                 or float(np.max(np.abs(q - self._q))) >= self.joint_threshold
                 or (gripper is not None and self._gripper is not None
                     and abs(float(gripper) - self._gripper) >= self.gripper_threshold)
                 or (command is not None and self._command is not None
                     and float(command) != self._command))
        if moved:
            self._q = q
            self._gripper = None if gripper is None else float(gripper)
            self._command = None if command is None else float(command)
            self.written += 1
        return moved

    def stats(self) -> dict:
        return {"joint_threshold_rad": self.joint_threshold,
                "gripper_threshold": self.gripper_threshold,
                "reference": "last written frame",
                "samples": self.sampled, "written": self.written,
                "skipped": self.sampled - self.written}


class ServerCamera:
    """What record/pedal_record.py's Episode needs to know about a camera,
    filled from the robot server's /cameras/info instead of an open device."""

    def __init__(self, name: str, info: dict, record_ir: bool):
        self.cfg = CamCfg(name, str(info["serial"]), int(info["width"]), int(info["height"]),
                          int(info["fps"]), ir=bool(record_ir), emitter=bool(info.get("emitter")))
        self.model = info.get("model") or "?"
        self.meta = dict(info.get("sensors") or {})
        self.calibration = info.get("device_calibration") or {"serial": self.cfg.serial}


class RobotEpisode(Episode):
    """A pedal-recorder episode with the robot-only columns added to frames.npz."""

    def __init__(self, d, cams, fps, args, info):
        super().__init__(d, cams, fps, args, info)
        for k in (*ROBOT_FIELDS, *ROBOT_SCALARS):
            self.rows[k] = []

    def add(self, samples, stale, state, robot: dict | None = None) -> bool:
        if not super().add(samples, stale, state):
            return False
        robot = robot or {}
        for k, n in ROBOT_FIELDS.items():
            self.rows[k].append(_vec(robot.get(k), n))
        for k in ROBOT_SCALARS:
            v = robot.get(k)
            self.rows[k].append(np.nan if v is None else float(v))
        return True


def robot_columns(state, action, q, action_t) -> dict:
    """The robot-only columns of one frame, from the server state and the
    teleop command in force when the frame was taken."""
    tip = state.fingertip_pose
    return {"fingertip_pos": tip.position, "fingertip_quat_xyzw": tip.orientation.as_quat(),
            "action_fingertip_pos": action.position,
            "action_fingertip_quat_xyzw": action.quat_xyzw,
            "action_delta": action.delta, "spacemouse_motion": action.motion,
            "action_joint_position": q, "action_gripper": action.gripper_latched,
            "spacemouse_button": action.button, "action_t": action_t}


def state_columns(state, stroke_mm: float = 85.0) -> dict:
    """The pedal recorder's state columns, from a RobotState.

    The server's gripper_value is the raw Robotiq reading, 1 = closed. It is
    stored flipped, 1 = open / 0 = closed, the convention of the gripper
    command (action_gripper), so state and action read the same way. The
    width is derived here from the nominal stroke: 0 mm when fully closed."""
    g = state.gripper_value
    opening = None if g is None else float(np.clip(1.0 - float(g), 0.0, 1.0))
    return {"t": time.time(), "tcp_pos": state.ee_position, "tcp_quat_xyzw": state.ee_quat_xyzw,
            "joint_values": state.joint_values, "ft_wrench": state.ft_wrench,
            "gripper": opening,
            "gripper_width_mm": None if opening is None else opening * stroke_mm}


class Bundler:
    """Turns successive GET /frames results into aligned bundles: one Sample
    per camera, a camera with no new frame repeating its last one as stale."""

    def __init__(self, cams: list[ServerCamera]):
        self.cams = cams
        self.reset()

    def reset(self):
        self.last: dict[str, Sample] = {}
        self.seq = 0

    def bundle(self, frames: dict) -> tuple[list[Sample], list[bool]]:
        self.seq += 1
        samples, stale = [], []
        for cam in self.cams:
            c, f, prev = cam.cfg, frames.get(cam.cfg.name), self.last.get(cam.cfg.name)
            if f is not None and (prev is None or f["frame_no"] != prev.frame_no):
                blank = None
                if c.ir and (f["ir_left"] is None or f["ir_right"] is None):
                    blank = np.zeros((c.height, c.width), np.uint8)   # IR missing: keep the files aligned
                s = Sample(self.seq, f["stamp"], f["ts_ms"], f["frame_no"], np.ascontiguousarray(f["rgb"]),
                           (f["ir_left"] if blank is None else blank) if c.ir else None,
                           (f["ir_right"] if blank is None else blank) if c.ir else None)
                self.last[c.name] = s
                samples.append(s)
                stale.append(False)
            else:
                if prev is None:                                      # nothing from this camera yet
                    prev = Sample(self.seq, time.time(), float("nan"), -1,
                                  np.zeros((c.height, c.width, 3), np.uint8),
                                  np.zeros((c.height, c.width), np.uint8) if c.ir else None,
                                  np.zeros((c.height, c.width), np.uint8) if c.ir else None)
                samples.append(prev)
                stale.append(True)
        return samples, stale


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="where episodes go (required)")
    p.add_argument("--title", default="episode", help="episode folder prefix: <out>/<title>_NNN")
    p.add_argument("--task", default="", help="task description stored in rollout.json")
    p.add_argument("--notes", default="")
    p.add_argument("--url", default="http://localhost:7000", help="robot server")
    p.add_argument("--camera-info", default=str(REPO / "config" / "camera_info.yaml"),
                   help="calibration file copied into every episode")
    p.add_argument("--ir-cameras", nargs="*", default=None, metavar="CAM",
                   help="cameras whose IR pair is recorded (default: every camera streaming IR "
                        "except the in-hand one; give none to record colour only)")
    p.add_argument("--joint-threshold", type=float, default=0.0002, metavar="RAD",
                   help="write a frame only if some joint moved at least this far since the "
                        "last written one [rad]; 0 = write every frame (default 0.0002)")
    p.add_argument("--gripper-threshold", type=float, default=0.01,
                   help="...or the gripper value (0..1) changed at least this much (default 0.01)")
    p.add_argument("--min-frames", type=int, default=16,
                   help="episodes with fewer written frames are deleted")
    p.add_argument("--home", action="store_true",
                   help="home the robot once at startup, before teleop begins")
    p.add_argument("--no-home-on-stop", dest="home_on_stop", action="store_false",
                   help="do not send the robot home when r stops an episode")
    p.add_argument("--no-auto-resume", dest="auto_resume", action="store_false",
                   help="after r stops an episode and the robot is home, wait for r "
                        "instead of starting the next episode straight away")
    p.add_argument("--home-wait", type=float, default=5.5,
                   help="after a home, the next episode starts this many seconds after the "
                        "home command was sent (default 5.5)")
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--queue", type=int, default=45, help="frames buffered per camera writer")
    p.add_argument("--rate", type=float, default=50.0, help="teleop control rate [Hz]")
    p.add_argument("--action-size", type=float, default=None,
                   help="spacemouse translation gain (default: the shared teleop tuning)")
    p.add_argument("--rotation-size", type=float, default=None)
    p.add_argument("--deadzone", type=float, default=None)
    p.add_argument("--max-lead", type=float, default=None)
    p.add_argument("--max-lead-rad", type=float, default=None)
    p.add_argument("--brake-ticks", type=int, default=None,
                   help="idle ticks before the release brake fires")
    p.add_argument("--no-brake", dest="brake", action="store_false", default=None)
    p.add_argument("--max-step-rad", type=float, default=0.05)
    p.add_argument("--damping", type=float, default=0.05)
    return p.parse_args(argv)


def main():
    args = parse_args()  # --help exits before any hardware/network object exists.
    if args.joint_threshold < 0 or args.gripper_threshold < 0:
        raise SystemExit("thresholds must be >= 0")

    from control.ik import DifferentialIK
    from control.robot_client import RobotClient
    from control.teleop import SpacemousePolicy, TeleopDriver
    from record.recorder import _git_commit, resolve_spacemouse_config, teleop_metadata

    robot = RobotClient(args.url)
    ctrl_space = robot.ctrl_space
    if ctrl_space not in (None, "cartesian", "joint"):
        raise SystemExit(f"the robot server at {args.url} reported unrecognised control "
                         f"space {ctrl_space!r}; expected 'cartesian' or 'joint'")
    drive_space = ctrl_space or "cartesian"

    try:
        cam_info = robot.cameras_info()
    except Exception as e:
        raise SystemExit(f"the robot server at {args.url} cannot describe its cameras ({e}).\n"
                         f"Restart it so it has the /frames endpoint, with the cameras attached:\n"
                         f"  ./scripts/start_all.sh --controller teleop")
    names = list(cam_info.get("names") or [])
    if not names:
        raise SystemExit(f"the robot server at {args.url} has no cameras")
    inhand = cam_info.get("inhand_camera")
    streaming_ir = [n for n in names if cam_info["cameras"][n].get("ir")]
    if args.ir_cameras is None:
        ir_names = [n for n in streaming_ir if n != inhand]
    else:
        bad = [n for n in args.ir_cameras if n not in streaming_ir]
        if bad:
            raise SystemExit(f"--ir-cameras {bad}: the server streams IR only for {streaming_ir} "
                             f"(set `ir: true` for a camera in {cam_info.get('config_path')})")
        ir_names = list(args.ir_cameras)
    cams = [ServerCamera(n, cam_info["cameras"][n], n in ir_names) for n in names]
    clock, fps = names[0], float(cams[0].cfg.fps)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    title = sanitize(args.title)

    ik = (DifferentialIK(frame="fingertip", damping=args.damping,
                         max_step_rad=args.max_step_rad) if drive_space == "joint" else None)
    policy_config = resolve_spacemouse_config(args, drive_space, ik)
    policy = SpacemousePolicy(policy_config)
    gate = MotionGate(args.joint_threshold, args.gripper_threshold)
    bundler = Bundler(cams)
    try:
        robot_cfg = robot.robot_config()
    except Exception as e:
        raise SystemExit(f"the robot server at {args.url} cannot report its robot configuration "
                         f"({e}).\nRestart it (./scripts/start_all.sh ...) so it has /robot/config.")
    robot_cfg.pop("ok", None)
    stroke_mm = float(robot_cfg.get("gripper_stroke_mm") or 85.0)
    impedance_text = (robot_cfg.get("impedance") or {}).pop("text", None)
    teleop_meta = teleop_metadata(policy_config, drive_space, args.rate)
    extra_meta = {
        "robot_config.json": json.dumps(robot_cfg, indent=2, sort_keys=True) + "\n",
        # config_mtime would make an untouched tuning file look like a new configuration
        "teleop.json": json.dumps({k: v for k, v in teleop_meta.items() if k != "config_mtime"},
                                  indent=2, sort_keys=True) + "\n",
    }
    if impedance_text:
        extra_meta["impedance.yaml"] = impedance_text
    ep_args = SimpleNamespace(crf=args.crf, queue=args.queue, config=cam_info.get("config_path"),
                              camera_info=args.camera_info, extra_meta=extra_meta)
    base_info = {
        "title": title, "kind": "robot_recording", "recorder": "record/robot_recorder.py",
        "task": args.task, "notes": args.notes, "config": cam_info.get("config_path"),
        "robot_url": args.url, "host": socket.gethostname(), "git_commit": _git_commit(),
        "control_space": drive_space, "inhand_camera": inhand, "clock_camera": clock,
        "ir_cameras": ir_names,
        "gripper_one_is": "open",
        "gripper_convention": "gripper (measured) and action_gripper (held spacemouse command) "
                              "are both 1 = open, 0 = closed. gripper = 1 - the robot server's "
                              "gripper_value; gripper_width_mm = gripper * nominal stroke",
        "tcp_frame": "robot end-effector frame (RobotClient.get_state ee_position); "
                     "fingertip_* and action_fingertip_* are in the fingertip frame",
        "teleop": teleop_meta, "compliance": robot_cfg.get("compliance"),
        "home_config": robot_cfg.get("home_config"), "server_task": robot_cfg.get("task"),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }

    state_lock = threading.Lock()          # guards `current` and the frames added to it
    current: dict = {"ep": None}
    latest = {"action": None, "q": None, "timestamp": None}
    # Host time before which no camera frame belongs to the episode: the
    # home command's time + --home-wait, so frames still in flight from the
    # trip home (the cameras lag the robot) are not taken.
    frames_after = {"t": 0.0}
    latest_lock = threading.Lock()
    stop = threading.Event()
    savers: list[threading.Thread] = []

    # One listener owns all recorder keys; policy keyboard_reset is disabled.
    from pynput import keyboard
    keys: queue.Queue[str] = queue.Queue()
    def on_press(key):
        char = getattr(key, "char", None)
        if char in ("r", "f", "h", "q"):
            keys.put(char)
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    def sampler():
        client = RobotClient(args.url, timeout=5.0)     # own HTTP session for this thread
        last_no, warned = None, 0.0
        while not stop.is_set():
            ep = current["ep"]
            if ep is None:
                last_no = None
                time.sleep(0.01)
                continue
            try:
                frames = client.get_frames(names, ir=ir_names, wait_cam=clock, after=last_no,
                                           timeout=0.25)
                f0 = frames.get(clock)
                if f0 is None or f0["frame_no"] == last_no:
                    continue                             # clock camera has nothing new
                last_no = f0["frame_no"]
                if f0.get("stamp") is not None and f0["stamp"] < frames_after["t"]:
                    continue                             # captured before the arm was home
                state = client.get_state()
            except Exception as e:                       # a dropped request must not end the thread
                if time.time() - warned > 2.0:
                    warned = time.time()
                    print(f"\n[recorder] could not read frames/state: {type(e).__name__}: {e}")
                time.sleep(0.05)
                continue
            with latest_lock:
                action, q, action_t = latest["action"], latest["q"], latest["timestamp"]
            if action is None:
                continue
            with state_lock:
                if current["ep"] is not ep:              # stopped while this bundle was fetched
                    continue
                if gate.accept(state.joint_values, state.gripper_value, action.gripper_latched):
                    samples, stale = bundler.bundle(frames)
                    ep.add(samples, stale, state_columns(state, stroke_mm),
                           robot_columns(state, action, q, action_t))
    sampler_thread = threading.Thread(target=sampler, daemon=True, name="sampler")

    def start_episode():
        d = next_rollout_dir(out, title)
        # What is drawn on the panel's camera feeds right now (randomization
        # positions): shared metadata, so a new meta folder only when it changes.
        try:
            m = robot.marks()
            if any(m.get("marks", {}).values()):
                extra_meta["marks.json"] = json.dumps(m, indent=1, sort_keys=True) + "\n"
            else:
                extra_meta.pop("marks.json", None)
        except Exception:
            pass                        # a server from before /marks existed
        with state_lock:
            gate.reset()
            bundler.reset()
            current["ep"] = RobotEpisode(d, cams, fps, ep_args, base_info)
        print(f"\n[r] recording {d.name}")

    def finish(ep, discard, stats):
        ep.info["motion_gate"] = stats
        ep.finish("discarded" if discard else "saved")
        n = ep.n_frames
        counts = f"{n} frames, {stats['skipped']} still samples skipped"
        if discard or n < args.min_frames:
            shutil.rmtree(ep.dir, ignore_errors=True)
            why = "discarded" if discard else f"dropped: only {n} frames (min {args.min_frames})"
            print(f"\n[{why}] {ep.dir.name}  ({counts})")
        else:
            extra = f", {ep.dropped} bundles dropped (disk too slow)" if ep.dropped else ""
            print(f"\n[saved] {ep.dir}  ({counts}{extra})")

    def stop_episode(discard=False):
        with state_lock:
            ep, current["ep"] = current["ep"], None
            stats = gate.stats()
        if ep is None:
            return
        # Encoding the backlog can take a moment; do it off the teleop loop.
        t = threading.Thread(target=finish, args=(ep, discard, stats), name="saver")
        t.start()
        savers.append(t)

    def wait_home(t_sent, key):
        """Hold until --home-wait seconds after the home command was sent."""
        frames_after["t"] = t_sent + args.home_wait
        left = frames_after["t"] - time.time()
        if left > 0:
            print(f"\n[{key}] waiting {left:.1f}s ({args.home_wait:g}s from the home command)")
            time.sleep(left)

    def go_home(driver, key):
        """Home, wait out --home-wait, re-anchor. A failed home
        must not end the session: the episode is already being saved, and h
        retries."""
        for attempt in (1, 2):
            print(f"\n[{key}] homing..." + (" (retry)" if attempt == 2 else ""))
            try:
                t_sent = time.time()
                robot.home()
                break
            except Exception as e:
                print(f"\n[home failed] {e}")
        else:
            print("\n[home failed twice] the robot may not be at home, and teleop may not "
                  "respond until it homes -- press h to try again; see the server log.")
            driver.reset_anchor()
            return False
        wait_home(t_sent, key)
        driver.reset_anchor()
        return True

    print(f"Driving in {drive_space} control space.\n"
          f"Cameras {names} @ {fps:g} fps (clock {clock}); IR pair recorded for {ir_names or 'none'}.\n"
          f"Episodes -> {out}/{title}_NNN\n"
          f"r=start/stop{'+home' if args.home_on_stop else ''}"
          f"{'+next episode' if args.home_on_stop and args.auto_resume else ''}  f=discard  h=home  q=quit   "
          f"(still frames are skipped: joint threshold {args.joint_threshold} rad)")
    try:
        if args.home:
            # Before the driver exists, so teleop anchors at the home pose.
            print("[--home] homing..."); t_sent = time.time(); robot.home(); wait_home(t_sent, "--home")
        with TeleopDriver(robot, policy, drive_space, ik=ik) as driver:
            sampler_thread.start()
            last_status_print = 0.0
            while not stop.is_set():
                tick = time.perf_counter()
                try:
                    while True:
                        key = keys.get_nowait()
                        if key == "r":
                            if current["ep"] is not None:
                                stop_episode()
                                if args.home_on_stop:
                                    # The episode is already closed, so the
                                    # trip home is not recorded.
                                    # Straight into the next episode, but only from
                                    # a known pose: not after a failed home.
                                    if go_home(driver, "r") and args.auto_resume:
                                        start_episode()
                            else: start_episode()
                        elif key == "f":
                            stop_episode(discard=True)
                        elif key == "h":
                            go_home(driver, "h")
                        elif key == "q": stop.set()
                except queue.Empty:
                    pass
                teleop = driver.step()
                with latest_lock:
                    latest["action"], latest["q"], latest["timestamp"] = (
                        teleop.action, teleop.q, time.time())
                if tick - last_status_print >= 0.1:
                    ep = current["ep"]
                    if ep is not None:
                        print(f"\rREC {ep.dir.name} written {gate.written:5d} "
                              f"skipped {gate.sampled - gate.written:5d} drop={ep.dropped} "
                              f"held={teleop.held} lag={driver.lagging}   ", end="", flush=True)
                    else:
                        print("\ridle -- press r to record" + " " * 50, end="", flush=True)
                    last_status_print = tick
                time.sleep(max(0.0, 1.0 / args.rate - (time.perf_counter() - tick)))
    except KeyboardInterrupt:
        print()
    finally:
        stop.set()
        stop_episode()
        listener.stop()
        if sampler_thread.is_alive():
            sampler_thread.join(timeout=2)
        for t in savers:
            t.join()


if __name__ == "__main__":
    main()
