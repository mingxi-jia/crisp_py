"""Commanded vs measured TCP pose of a policy rollout, logged as it runs.

deploy/deploy_sphere.py writes one of these for every live rollout:
<rollout>/commands.csv. The first columns are exactly those of
deploy/debug_teleop_log.py, so the same tools read it:

    python -m deploy.debug_teleop_plot rollouts/<title>_NNN/commands.csv --show
    python -m deploy.deploy_sphere ... --live-vis        # the live plot, as for teleop

A thread samples at --log-hz (default 50): each row pairs the newest measured
state with the target most recently sent to the robot. The control loop only
hands over each target it sends, so logging adds no request to it, and rows
keep coming while the policy is inferring (target still, arm settling).

Unlike the teleop log, poses here are of fr3_hand_tcp (what this loop
commands), not the fingertip. The sub-stepped target moves ahead of the arm on
purpose, so the error while moving is tracking lag, not a fault.

Columns (the teleop log's, then the rollout's own)
    t              seconds since the log started (local clock, at the state read)
    state_ts       server timestamp of the measured state
    cmd_*          the servo target in force: position [m] / quaternion (xyzw)
    meas_*         measured TCP position [m] / quaternion (xyzw)
    pos_err_mm     |cmd - meas| translation
    rot_err_deg    angle between cmd and meas orientation
    motion_*       always 0 (no spacemouse); idle is always 1
    lead_clamped   1 when a safety limit changed this tick's target
    held           1 when the server ignored the command (paused / takeover)
    events         the safety limits applied this tick, '|' separated
    gripper_cmd    gripper command in force (1 open, 0 closed)
    gripper_meas   measured gripper value as the server reports it (1 = CLOSED)
    cmd_q*         empty (cartesian control)
    meas_q*        measured joint values
    tick           policy tick the target belongs to
    cmd_age_s      how long ago that target was sent
    goal_*         the policy's target for the END of the tick (cmd_* sub-steps toward it)
    gripper_open_meas   1 - gripper_meas: measured, 1 = open, as gripper_cmd
"""

from __future__ import annotations

import csv
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

POSE = ("x", "y", "z", "qx", "qy", "qz", "qw")
# Must stay the leading columns of deploy/debug_teleop_log.py's HEADER.
TELEOP_HEADER = (
    ["t", "state_ts"] + [f"cmd_{a}" for a in POSE] + [f"meas_{a}" for a in POSE]
    + ["pos_err_mm", "rot_err_deg"]
    + [f"motion_{a}" for a in ("x", "y", "z", "roll", "pitch", "yaw")]
    + ["idle", "lead_clamped", "held", "events", "gripper_cmd", "gripper_meas"]
    + [f"cmd_q{i}" for i in range(1, 8)] + [f"meas_q{i}" for i in range(1, 8)])
HEADER = TELEOP_HEADER + ["tick", "cmd_age_s"] + [f"goal_{a}" for a in POSE] + ["gripper_open_meas"]


def make_row(t, state, cmd: dict, now: float) -> tuple[list, float, float]:
    """One CSV row from a measured RobotState and the command in force."""
    meas_pos = np.asarray(state.ee_position, dtype=np.float64)
    meas_quat = np.asarray(state.ee_quat_xyzw, dtype=np.float64)
    pos_err = 1e3 * float(np.linalg.norm(cmd["pos"] - meas_pos))
    rot_err = float(np.degrees((R.from_quat(cmd["quat"]) * R.from_quat(meas_quat).inv()).magnitude()))
    g = state.gripper_value
    limited = cmd["limited"]
    f6 = lambda v: [f"{x:.6f}" for x in v]
    row = ([f"{t:.4f}", f"{state.timestamp:.4f}"] + f6(cmd["pos"]) + f6(cmd["quat"])
           + f6(meas_pos) + f6(meas_quat) + [f"{pos_err:.3f}", f"{rot_err:.3f}"]
           + ["0.0000"] * 6
           + [1, int(bool(limited)), int(bool(cmd["held"])), "|".join(limited),
              "" if cmd["gripper"] is None else f"{cmd['gripper']:.1f}",
              "" if g is None else f"{g:.4f}"]
           + [""] * 7 + f6(np.asarray(state.joint_values).ravel()[:7])
           + [cmd["tick"], f"{now - cmd['sent']:.4f}"] + f6(cmd["goal_pos"]) + f6(cmd["goal_quat"])
           + ["" if g is None else f"{1.0 - g:.4f}"])
    return row, pos_err, rot_err


class CommandLog:
    """Samples the measured pose in a thread and logs it against the newest target."""

    def __init__(self, url: str, path, hz: float = 50.0, live_vis: bool = False,
                 window: float = 10.0, client=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.period = 1.0 / float(hz)
        self.live_vis, self.window = live_vis, window
        self._url, self._client = url, client
        self._cmd = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._viewer = None
        self._pos_err: list[float] = []
        self._rot_err: list[float] = []
        self.error = None
        self.n_rows = 0

    def start(self):
        self._file = open(self.path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(HEADER)
        self._file.flush()
        if self.live_vis:
            # Own process, so drawing cannot slow the control loop; own session,
            # so Ctrl+C on the rollout leaves the plot up for a look afterwards.
            self._viewer = subprocess.Popen(
                [sys.executable, "-m", "deploy.debug_teleop_plot", str(self.path),
                 "--live-vis", "--window", str(self.window)], start_new_session=True)
        self._thread = threading.Thread(target=self._run, daemon=True, name="command-log")
        self._thread.start()
        return self

    def command(self, pos, quat, tick: int, goal_pos=None, goal_quat=None, gripper=None,
                limited=(), result: dict | None = None):
        """Record the target just sent with robot.servo(); `result` is its reply."""
        pos, quat = np.array(pos, dtype=np.float64), np.array(quat, dtype=np.float64)
        r = result or {}
        cmd = {"pos": pos, "quat": quat, "tick": int(tick), "gripper": gripper,
               "goal_pos": pos if goal_pos is None else np.array(goal_pos, dtype=np.float64),
               "goal_quat": quat if goal_quat is None else np.array(goal_quat, dtype=np.float64),
               "limited": tuple(limited), "sent": time.perf_counter(),
               "held": bool(r.get("paused") or r.get("takeover"))}
        with self._lock:
            self._cmd = cmd

    def _run(self):
        if self._client is None:
            from control.robot_client import RobotClient
            self._client = RobotClient(self._url)       # own HTTP session for this thread
        t0 = time.perf_counter()
        warned = 0.0
        while not self._stop.is_set():
            tick = time.perf_counter()
            with self._lock:
                cmd = self._cmd
            if cmd is not None:                          # nothing to compare before the first target
                try:
                    now = time.perf_counter()
                    state = self._client.get_state()
                    row, pe, re = make_row(now - t0, state, cmd, now)
                    self._writer.writerow(row)
                    if self._viewer is not None:
                        self._file.flush()
                    self._pos_err.append(pe)
                    self._rot_err.append(re)
                    self.n_rows += 1
                except Exception as e:                   # a logging problem must not stop a rollout
                    self.error = f"{type(e).__name__}: {e}"
                    if time.time() - warned > 5.0:
                        warned = time.time()
                        print(f"\n[command log] {self.error}")
            self._stop.wait(max(0.0, self.period - (time.perf_counter() - tick)))

    def stop(self) -> dict:
        """Close the file. Returns a summary for rollout.json."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
            self._file.close()
        out = {"file": self.path.name, "rows": self.n_rows, "rate_hz": 1.0 / self.period,
               "frame": "fr3_hand_tcp in the robot base"}
        if self.error:
            out["error"] = self.error
        if self._pos_err:
            p, r = np.array(self._pos_err), np.array(self._rot_err)
            out["pos_err_mm"] = {"mean": float(p.mean()), "p95": float(np.percentile(p, 95)),
                                 "max": float(p.max())}
            out["rot_err_deg"] = {"mean": float(r.mean()), "p95": float(np.percentile(r, 95)),
                                  "max": float(r.max())}
        return out
