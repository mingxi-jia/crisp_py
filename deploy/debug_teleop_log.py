"""Spacemouse teleoperation that logs commanded target vs measured pose.

Run this INSTEAD of deploy_spacemouse.py (they both drive the arm, so not at
the same time). It is the same loop -- same tuning from config/teleop.yaml,
same TeleopDriver -- plus one CSV row per tick:

    python -m deploy.debug_teleop_log
    python -m deploy.debug_teleop_log --out /tmp/swing.csv --action-size 0.008

    python -m deploy.debug_teleop_log --live-vis    # also open the live plot

    'r'       re-home and re-anchor
    'i'       (in the --live-vis window) clear the plot, start a fresh window
    Ctrl+C    stop, close the CSV, print a summary

Each row pairs the pose measured at the START of the tick with the target
commanded during it, both in fingertip frame. The measurement therefore
predates the command by one tick; shift by a row when estimating lag.

Columns
    t              seconds since start (local clock, at the state read)
    state_ts       server timestamp of the measured state
    cmd_*          commanded fingertip position [m] / quaternion (xyzw)
    meas_*         measured fingertip position [m] / quaternion (xyzw)
    pos_err_mm     |cmd - meas| translation
    rot_err_deg    angle between cmd and meas orientation
    motion_*       spacemouse reading after deadzone, -1..1 (all zero = hands off)
    idle           1 when every motion_* is zero
    lead_clamped   1 when the safety leash pulled the target back this tick
    held           1 when the server ignored the command (paused / takeover)
    events         TeleopDriver events this tick, '|' separated
    gripper_cmd    latched gripper command (1 open, 0 closed)
    gripper_meas   measured gripper value
    cmd_q*         joint target sent (joint control space only, else empty)
    meas_q*        measured joint values

In joint control space the arm is sent cmd_q*, not cmd_* directly; while idle
that is the last joint command latched, so a small constant pos_err after
release is expected there.

The summary lists the hands-off stretches where the arm moved most, and says
whether the commanded target moved too. Target still + arm moving means the
controller (or something physical) is doing it; target moving with zero
motion means the teleop logic is.
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from control.ik import DifferentialIK
from control.robot_client import RobotClient
from control.teleop import SpacemousePolicy, resolve_spacemouse_config
from control.teleop.driver import TeleopDriver

AXES = ("x", "y", "z", "roll", "pitch", "yaw")
HEADER = (
    ["t", "state_ts"]
    + [f"cmd_{a}" for a in ("x", "y", "z", "qx", "qy", "qz", "qw")]
    + [f"meas_{a}" for a in ("x", "y", "z", "qx", "qy", "qz", "qw")]
    + ["pos_err_mm", "rot_err_deg"]
    + [f"motion_{a}" for a in AXES]
    + ["idle", "lead_clamped", "held", "events", "gripper_cmd", "gripper_meas"]
    + [f"cmd_q{i}" for i in range(1, 8)]
    + [f"meas_q{i}" for i in range(1, 8)]
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:7000")
    p.add_argument("--out", default=None,
                   help="CSV path (default: logs/debug_teleop/<timestamp>.csv)")
    p.add_argument("--rate", type=float, default=50.0, help="control rate [Hz]")
    p.add_argument("--n-steps", type=int, default=None,
                   help="stop after this many steps (default: until Ctrl+C)")
    p.add_argument("--home", action="store_true", help="home before starting")
    # Same tuning overrides as deploy_spacemouse.py; None = config/teleop.yaml.
    p.add_argument("--action-size", type=float, default=None)
    p.add_argument("--rotation-size", type=float, default=None)
    p.add_argument("--deadzone", type=float, default=None)
    p.add_argument("--max-lead", type=float, default=None)
    p.add_argument("--max-lead-rad", type=float, default=None)
    p.add_argument("--brake-ticks", type=int, default=None)
    p.add_argument("--no-brake", dest="brake", action="store_false", default=None)
    p.add_argument("--max-step-rad", type=float, default=0.05)
    p.add_argument("--damping", type=float, default=0.05)
    p.add_argument("--live-vis", action="store_true",
                   help="open deploy.debug_teleop_plot --live-vis on this log "
                        "(separate process, so it cannot slow the control loop)")
    p.add_argument("--window", type=float, default=10.0,
                   help="--live-vis: seconds of history shown")
    p.add_argument("--idle-min-s", type=float, default=0.5,
                   help="summary: shortest hands-off stretch worth reporting")
    return p.parse_args()


def make_row(t, step, lead_clamped):
    """One CSV row from a TeleopStep. Returns (row, cmd_pos, meas_pos, idle)."""
    state, action = step.state, step.action
    meas = state.fingertip_pose
    meas_pos = np.asarray(meas.position, dtype=np.float64)
    meas_quat = meas.orientation.as_quat()
    cmd_pos = np.asarray(action.position, dtype=np.float64)
    cmd_quat = np.asarray(action.quat_xyzw, dtype=np.float64)

    pos_err_mm = 1e3 * float(np.linalg.norm(cmd_pos - meas_pos))
    rot_err_deg = float(np.degrees(
        (R.from_quat(cmd_quat) * meas.orientation.inv()).magnitude()))
    motion = np.asarray(action.motion, dtype=np.float64)
    idle = not np.any(motion)

    cmd_q = [""] * 7 if step.q is None else [f"{v:.6f}" for v in step.q]
    meas_q = [f"{v:.6f}" for v in np.asarray(state.joint_values).ravel()[:7]]
    gripper_meas = "" if state.gripper_value is None else f"{state.gripper_value:.4f}"

    row = ([f"{t:.4f}", f"{state.timestamp:.4f}"]
           + [f"{v:.6f}" for v in cmd_pos] + [f"{v:.6f}" for v in cmd_quat]
           + [f"{v:.6f}" for v in meas_pos] + [f"{v:.6f}" for v in meas_quat]
           + [f"{pos_err_mm:.3f}", f"{rot_err_deg:.3f}"]
           + [f"{v:.4f}" for v in motion]
           + [int(idle), int(bool(lead_clamped)), int(step.held),
              "|".join(step.events), f"{action.gripper_latched:.1f}", gripper_meas]
           + cmd_q + meas_q)
    return row, cmd_pos, meas_pos, idle


def summarize(samples, idle_min_s, brake_ticks):
    """Print tracking error and the hands-off stretches where the arm moved.

    ``samples`` is a list of (t, cmd_pos, meas_pos, idle, pos_err_mm,
    rot_err_deg), with None marking a break in the log (re-home).
    """
    rows = [s for s in samples if s is not None]
    if not rows:
        print("No samples logged.")
        return
    pos_err = np.array([s[4] for s in rows])
    rot_err = np.array([s[5] for s in rows])
    n_idle = sum(1 for s in rows if s[3])
    print(f"\n{len(rows)} samples over {rows[-1][0] - rows[0][0]:.1f} s, "
          f"{n_idle} hands-off.")
    print(f"  pos err  mean {pos_err.mean():6.1f}  p95 {np.percentile(pos_err, 95):6.1f}"
          f"  max {pos_err.max():6.1f} mm")
    print(f"  rot err  mean {rot_err.mean():6.2f}  p95 {np.percentile(rot_err, 95):6.2f}"
          f"  max {rot_err.max():6.2f} deg")

    # Split into runs of consecutive hands-off ticks.
    stretches, current = [], []
    for s in samples:
        if s is not None and s[3]:
            current.append(s)
        else:
            if current:
                stretches.append(current)
            current = []
    if current:
        stretches.append(current)

    report = []
    for stretch in stretches:
        duration = stretch[-1][0] - stretch[0][0]
        if duration < idle_min_s:
            continue
        # The brake re-anchors the target on the first tick(s) by design;
        # only target motion after that is unexplained.
        settled = stretch[brake_ticks:] or stretch[-1:]
        cmd = np.array([s[1] for s in settled])
        target_move = 1e3 * float(np.linalg.norm(cmd - cmd[-1], axis=1).max())
        meas = np.array([s[2] for s in stretch])
        # How far the arm strayed from where it finally came to rest.
        arm_move = 1e3 * float(np.linalg.norm(meas - meas[-1], axis=1).max())
        report.append((arm_move, stretch[0][0], duration, target_move))

    if not report:
        print(f"No hands-off stretch of at least {idle_min_s:.1f} s.")
        return
    report.sort(reverse=True)
    print(f"\nHands-off stretches (>= {idle_min_s:.1f} s), largest arm motion first:")
    print("   start[s]   length[s]   arm moved[mm]   target moved[mm]")
    for arm_move, start, duration, target_move in report[:8]:
        print(f"   {start:8.2f}   {duration:9.2f}   {arm_move:13.1f}   {target_move:16.2f}")
    print("  arm moved    = farthest the measured fingertip was from its final "
          "resting point\n"
          "  target moved = commanded target motion after the release brake "
          "(should be 0)")


def run(driver, robot, writer, rate, n_steps=None, flush=None):
    """Drive the teleop loop, writing one row per tick. Returns the samples.

    ``flush``, if given, is called after every row so a live viewer tailing
    the file sees it straight away.
    """
    period = 1.0 / rate
    samples = []
    step_count = 0
    start = time.perf_counter()
    try:
        while n_steps is None or step_count < n_steps:
            tick = time.perf_counter()
            step = driver.step()

            if step.action.reset:
                print("[r] re-homing...")
                robot.home()
                driver.reset_anchor()
                samples.append(None)          # do not join stretches across it
                continue

            lead_clamped = getattr(driver.policy, "lead_clamped", False)
            row, cmd_pos, meas_pos, idle = make_row(tick - start, step, lead_clamped)
            writer.writerow(row)
            if flush is not None:
                flush()
            samples.append((tick - start, cmd_pos, meas_pos, idle,
                            float(row[16]), float(row[17])))

            for event in step.events:
                print(f"  [{event}] t={tick - start:.2f}s")

            step_count += 1
            time.sleep(max(0.0, period - (time.perf_counter() - tick)))
    except KeyboardInterrupt:
        print("\nStopped.")
    return samples


def main():
    args = parse_args()
    robot = RobotClient(args.url)

    ctrl_space = robot.ctrl_space
    if ctrl_space not in (None, "cartesian", "joint"):
        raise SystemExit(f"robot server reported unrecognised control space "
                         f"{ctrl_space!r}; expected 'cartesian' or 'joint'")
    drive_space = ctrl_space or "cartesian"

    ik = (DifferentialIK(frame="fingertip", damping=args.damping,
                         max_step_rad=args.max_step_rad)
          if drive_space == "joint" else None)
    config = resolve_spacemouse_config(
        drive_space, ik=ik, action_size=args.action_size,
        rotation_size=args.rotation_size, deadzone=args.deadzone,
        max_lead_m=args.max_lead, max_lead_rad=args.max_lead_rad,
        brake_on_release=args.brake, brake_release_ticks=args.brake_ticks)
    policy = SpacemousePolicy(config)

    out = Path(args.out or
               f"logs/debug_teleop/{time.strftime('%Y%m%d_%H%M%S')}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.home:
        print("Homing...")
        robot.home()

    print(f"Driving in {drive_space} control space, "
          f"action_size={config.action_size:.3f}, logging to {out}")
    print(f"Teleoperating at {args.rate:.0f} Hz. 'r' to re-home, Ctrl+C to stop.")
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        f.flush()
        viewer = None
        if args.live_vis:
            # start_new_session keeps the terminal's Ctrl+C from reaching the
            # viewer, so the plot stays up for a look after teleop stops.
            viewer = subprocess.Popen(
                [sys.executable, "-m", "deploy.debug_teleop_plot", str(out),
                 "--live-vis", "--window", str(args.window)],
                start_new_session=True)
        with TeleopDriver(robot, policy, drive_space, ik=ik) as driver:
            samples = run(driver, robot, writer, args.rate, args.n_steps,
                          flush=f.flush if viewer else None)

    brake_ticks = (max(1, config.brake_release_ticks)
                   if config.brake_on_release else 0)
    summarize(samples, args.idle_min_s, brake_ticks)
    print(f"\nwrote {out}")
    if args.live_vis:
        print("The live plot window is still open; close it when done.")


if __name__ == "__main__":
    main()
