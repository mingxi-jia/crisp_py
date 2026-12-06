"""Replay a recorded episode on the robot.

    ./scripts/start_all.sh --controller joint          # joint-space replay (recommended)
    python -m record.replay episodes/test_pilot/episode_016 [--speed 0.5]

    python -m record.replay <episode> --dry-run         # check + summarise, no robot

Works on any episode with frames.npz from record/pilot_record.py,
record/robot_recorder.py or record/pedal_record.py (with robot state).

What is replayed depends on the controller the server runs:

    joint space      (--controller joint / joint_compliant): the recorded
                     joint_values, streamed with /servo_joint. Reproduces the
                     demo's arm configuration exactly (elbow, null space).
    cartesian space  (--controller teleop / policy / stiff1000 ...): the
                     recorded end-effector pose (tcp_pos, tcp_quat_xyzw),
                     streamed with /servo.
    fci_programming  refused: zero stiffness, the arm would ignore the targets.

The gripper follows the recorded command (action_gripper, 1 = open), or the
measured opening when an episode has no command column, switched at the same
moments as in the demo.

Steps:
  1. Clean: rows whose joints disagree with the recorded end-effector pose by
     more than --max-fk-error (forward kinematics; the server occasionally
     reports a placeholder joint vector for a frame) are re-interpolated from
     their neighbours. Then speed limits are checked: the replay is refused
     if --speed would exceed --max-joint-vel or --max-tcp-vel.
  2. [Enter] Move slowly to the first frame (--approach-speed) and set the
     gripper to its first state.
  3. [Enter] Play the trajectory at --rate Hz, interpolating between the
     recorded frames, --speed x real time.
  4. Report how closely the arm followed (joint and end-effector error).
Ctrl+C at any point stops streaming: the impedance controller holds the last
target, so the arm stops where it is. --yes skips both confirmations.
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp


# --------------------------------------------------------------------------
# Loading and cleaning (no robot needed)
# --------------------------------------------------------------------------
class Demo:
    """One episode's trajectory, cleaned, with interpolation helpers."""

    def __init__(self, episode: Path, start: int = 0, end: int | None = None,
                 max_fk_error: float = 0.01):
        self.dir = Path(episode).expanduser().resolve()
        f = self.dir / "frames.npz"
        if not f.is_file():
            raise SystemExit(f"{f} not found (is {self.dir} an episode folder?)")
        z = np.load(f)
        need = ("t", "joint_values", "tcp_pos", "tcp_quat_xyzw")
        missing = [k for k in need if k not in z.files]
        if missing:
            raise SystemExit(f"{f} has no {missing}: not a robot episode")
        sl = slice(start, end)
        t = np.asarray(z["t"], np.float64)[sl]
        self.q = np.asarray(z["joint_values"], np.float64)[sl].copy()
        self.pos = np.asarray(z["tcp_pos"], np.float64)[sl].copy()
        self.quat = np.asarray(z["tcp_quat_xyzw"], np.float64)[sl].copy()
        if "action_gripper" in z.files and np.isfinite(z["action_gripper"][sl]).any():
            g, self.gripper_source = np.asarray(z["action_gripper"], np.float64)[sl], "action_gripper"
        elif "gripper" in z.files and np.isfinite(z["gripper"][sl]).any():
            g, self.gripper_source = np.asarray(z["gripper"], np.float64)[sl], "gripper (measured)"
        else:
            g, self.gripper_source = np.full(len(t), np.nan), None
        if len(t) < 2:
            raise SystemExit(f"{self.dir.name}: fewer than 2 frames in the selected range")
        self.t = t - t[0]
        self.gripper = self._gripper_commands(g)
        self.repaired = self._repair(max_fk_error)

    @staticmethod
    def _gripper_commands(g):
        """Binary open (1) / closed (0) per frame; NaN rows hold the last value."""
        out = np.full(len(g), np.nan)
        last = np.nan
        for i, v in enumerate(g):
            if np.isfinite(v):
                last = 1.0 if v >= 0.5 else 0.0
            out[i] = last
        first = out[np.isfinite(out)]
        if len(first):
            out[~np.isfinite(out)] = first[0]          # leading NaNs take the first known value
        return out

    def _repair(self, max_fk_error: float) -> list[int]:
        """Rows whose joints disagree with the recorded EE pose (or are not
        finite) get joints and pose interpolated in time from good rows."""
        from control.projection import Chain, fk_residual
        chain = Chain.from_urdf()
        bad = np.zeros(len(self.t), bool)
        for i in range(len(self.t)):
            if not (np.isfinite(self.q[i]).all() and np.isfinite(self.pos[i]).all()
                    and np.isfinite(self.quat[i]).all()):
                bad[i] = True
                continue
            bad[i] = fk_residual(chain, self.q[i], self.pos[i])[0] > max_fk_error
        if bad.all():
            raise SystemExit(f"{self.dir.name}: no frame's joints match its end-effector pose -- "
                             f"wrong robot model, or not this robot's data")
        if bad.any():
            good = np.flatnonzero(~bad)
            for j in range(7):
                self.q[bad, j] = np.interp(self.t[bad], self.t[good], self.q[good, j])
            for j in range(3):
                self.pos[bad, j] = np.interp(self.t[bad], self.t[good], self.pos[good, j])
            # orientation: slerp between good rows (clamped at the ends)
            rots = Slerp(self.t[good], R.from_quat(self.quat[good]))
            self.quat[bad] = rots(np.clip(self.t[bad], self.t[good][0], self.t[good][-1])).as_quat()
        self._slerp = Slerp(self.t, R.from_quat(self.quat))
        return [int(i) for i in np.flatnonzero(bad)]

    @property
    def duration(self) -> float:
        return float(self.t[-1])

    def joint_vel(self) -> np.ndarray:
        """Per-joint peak speed [rad/s] at 1x."""
        return np.abs(np.diff(self.q, axis=0) / np.diff(self.t)[:, None]).max(axis=0)

    def tcp_vel(self) -> float:
        """Peak end-effector speed [m/s] at 1x."""
        return float((np.linalg.norm(np.diff(self.pos, axis=0), axis=1) / np.diff(self.t)).max())

    def q_at(self, s: float) -> np.ndarray:
        return np.array([np.interp(s, self.t, self.q[:, j]) for j in range(7)])

    def pose_at(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        s = float(np.clip(s, 0.0, self.duration))
        p = np.array([np.interp(s, self.t, self.pos[:, j]) for j in range(3)])
        return p, self._slerp(s).as_quat()

    def gripper_at(self, s: float) -> float:
        i = int(np.searchsorted(self.t, s, side="right")) - 1
        return float(self.gripper[max(0, min(i, len(self.t) - 1))])

    def gripper_events(self) -> list[tuple[float, float]]:
        g = self.gripper
        idx = np.flatnonzero(np.isfinite(g[1:]) & (g[1:] != g[:-1])) + 1
        return [(float(self.t[i]), float(g[i])) for i in idx]


# --------------------------------------------------------------------------
# Robot side
# --------------------------------------------------------------------------
class StateLog:
    """Polls /get_state in the background so the control loop only sends."""

    def __init__(self, url: str, hz: float = 30.0):
        from control.robot_client import RobotClient
        self.client = RobotClient(url, timeout=2.0)
        self.period = 1.0 / hz
        self.rows: list[tuple[float, np.ndarray, np.ndarray]] = []
        self.recording = threading.Event()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="state-log")
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            t0 = time.time()
            if self.recording.is_set():
                try:
                    st = self.client.get_state()
                    self.rows.append((time.time(), np.asarray(st.joint_values, float)[:7],
                                      np.asarray(st.ee_position, float)))
                except Exception:
                    pass
            time.sleep(max(0.0, self.period - (time.time() - t0)))

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1.0)


def confirm(msg: str, yes: bool):
    if yes:
        print(msg + " [--yes]")
        return
    try:
        input(msg + "  [Enter = go, Ctrl+C = abort] ")
    except EOFError:
        raise SystemExit("no terminal to confirm on; pass --yes to run unattended")


def send_checked(resp: dict, what: str):
    if resp.get("applied") is False:
        why = "takeover active" if resp.get("takeover") else "server paused"
        raise RuntimeError(f"{what} not applied ({why}); stopping")


def approach(robot, demo: Demo, space: str, args):
    """Move from wherever the arm is to the first frame, slowly."""
    st = robot.get_state()
    if space == "joint":
        q_now = np.asarray(st.joint_values, float)[:7]
        q0 = demo.q[0]
        dist = float(np.abs(q0 - q_now).max())
        dur = max(2.0, dist / args.approach_speed)
        print(f"approach: largest joint move {np.degrees(dist):.1f} deg over {dur:.1f} s")
        n = max(2, int(dur * args.rate))
        t0 = time.time()
        for k in range(1, n + 1):
            a = k / n
            a = 0.5 - 0.5 * np.cos(np.pi * a)            # ease in / out
            send_checked(robot.servo_joint(q_now + a * (q0 - q_now)), "approach")
            time.sleep(max(0.0, t0 + k / args.rate - time.time()))
    else:
        p0, quat0 = demo.pose_at(0.0)
        dist = float(np.linalg.norm(p0 - np.asarray(st.ee_position, float)))
        print(f"approach: {dist * 100:.1f} cm straight line at {args.approach_tcp_speed:g} m/s")
        robot.goto(p0, quat0, use_move_to=True, speed=args.approach_tcp_speed, fingertip=False)
    g0 = demo.gripper_at(0.0)
    if np.isfinite(g0):
        robot.set_gripper(g0)
    time.sleep(args.settle)
    st = robot.get_state()
    if space == "joint":
        err = float(np.abs(np.asarray(st.joint_values, float)[:7] - demo.q[0]).max())
        print(f"at start: largest joint error {np.degrees(err):.2f} deg")
    else:
        err = float(np.linalg.norm(np.asarray(st.ee_position, float) - demo.pos[0]))
        print(f"at start: end-effector {err * 1000:.1f} mm from the first frame")


def play(robot, demo: Demo, space: str, args, log: StateLog) -> float:
    """Stream the trajectory. Returns the replay's start time (host clock)."""
    period, speed = 1.0 / args.rate, args.speed
    events = demo.gripper_events()
    g_sent = demo.gripper_at(0.0)
    total = demo.duration / speed
    log.recording.set()
    t0 = time.time()
    k, last_print = 0, 0.0
    while True:
        now = time.time()
        s = (now - t0) * speed                            # time in the demo
        done = s >= demo.duration
        s = min(s, demo.duration)
        if space == "joint":
            send_checked(robot.servo_joint(demo.q_at(s)), "servo_joint")
        else:
            p, quat = demo.pose_at(s)
            send_checked(robot.servo(p, quat, fingertip=False), "servo")
        g = demo.gripper_at(s)
        if np.isfinite(g) and g != g_sent:
            robot.set_gripper(g)
            g_sent = g
            print(f"\n  gripper {'open' if g else 'close'} at {s:.2f} s")
        if now - last_print > 0.2:
            last_print = now
            print(f"\r  replay {s:6.2f} / {demo.duration:.2f} s  ({100 * s / demo.duration:5.1f}%)",
                  end="", flush=True)
        if done:
            break
        k += 1
        time.sleep(max(0.0, t0 + k * period - time.time()))
    print(f"\r  replay {demo.duration:6.2f} / {demo.duration:.2f} s  (100.0%)  "
          f"took {time.time() - t0:.1f} s for {total:.1f} s planned, "
          f"{len(events)} gripper switch(es)")
    time.sleep(args.settle)                               # let the arm catch the last target
    log.recording.clear()
    return t0


def tracking_report(demo: Demo, log: StateLog, t0: float, speed: float):
    rows = [r for r in log.rows if r[0] >= t0]
    if len(rows) < 5:
        print("tracking: too few state samples to report")
        return
    s = np.clip((np.array([r[0] for r in rows]) - t0) * speed, 0, demo.duration)
    q = np.array([r[1] for r in rows])
    p = np.array([r[2] for r in rows])
    q_ref = np.array([demo.q_at(x) for x in s])
    p_ref = np.array([demo.pose_at(x)[0] for x in s])
    jq = np.abs(q - q_ref)
    dp = np.linalg.norm(p - p_ref, axis=1) * 1000
    print("tracking (measured vs recorded at the same moment of the demo):")
    print(f"  end-effector  mean {dp.mean():.1f} mm   p95 {np.percentile(dp, 95):.1f} mm   "
          f"max {dp.max():.1f} mm")
    print(f"  joints        mean {np.degrees(jq.mean()):.2f} deg   max {np.degrees(jq.max()):.2f} deg "
          f"(joint {int(np.argmax(jq.max(axis=0))) + 1})")
    end = np.linalg.norm(p[-1] - demo.pos[-1]) * 1000
    print(f"  final pose    {end:.1f} mm from the last recorded frame")


# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("episode", help="episode folder (holds frames.npz)")
    p.add_argument("--url", default="http://localhost:7000", help="robot server")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed, 0.5 = half speed")
    p.add_argument("--rate", type=float, default=50.0, help="command rate [Hz]")
    p.add_argument("--start", type=int, default=0, help="first frame to replay")
    p.add_argument("--end", type=int, default=None, help="frame to stop before (default: the end)")
    p.add_argument("--approach-speed", type=float, default=0.3,
                   help="joint replay: top joint speed for the move to the start [rad/s]")
    p.add_argument("--approach-tcp-speed", type=float, default=0.05,
                   help="cartesian replay: speed of the move to the start [m/s]")
    p.add_argument("--settle", type=float, default=1.0, help="pause after the approach and at the end [s]")
    p.add_argument("--max-joint-vel", type=float, default=1.5,
                   help="refuse a replay whose peak joint speed (x --speed) exceeds this [rad/s]")
    p.add_argument("--max-tcp-vel", type=float, default=0.5,
                   help="refuse a replay whose peak end-effector speed (x --speed) exceeds this [m/s]")
    p.add_argument("--max-fk-error", type=float, default=0.01,
                   help="rows whose joints are this far [m] from the recorded EE pose are repaired")
    p.add_argument("--no-gripper", action="store_true", help="do not command the gripper")
    p.add_argument("--yes", action="store_true", help="skip the two confirmations")
    p.add_argument("--dry-run", action="store_true", help="load, clean and check only; no robot")
    return p.parse_args(argv)


def main():
    args = parse_args()
    if args.speed <= 0 or args.rate <= 0:
        raise SystemExit("--speed and --rate must be > 0")
    demo = Demo(args.episode, args.start, args.end, args.max_fk_error)
    if args.no_gripper:
        demo.gripper[:] = np.nan

    jv, tv = demo.joint_vel() * args.speed, demo.tcp_vel() * args.speed
    events = demo.gripper_events()
    print(f"{demo.dir}")
    print(f"  {len(demo.t)} frames, {demo.duration:.1f} s recorded -> {demo.duration / args.speed:.1f} s "
          f"at {args.speed:g}x")
    print(f"  peak joint speed {jv.max():.2f} rad/s (joint {int(np.argmax(jv)) + 1}), "
          f"peak end-effector speed {tv:.3f} m/s")
    if demo.repaired:
        print(f"  repaired {len(demo.repaired)} frame(s) whose joints did not match the recorded "
              f"end-effector pose: {demo.repaired[:12]}{' ...' if len(demo.repaired) > 12 else ''}")
    print(f"  gripper ({demo.gripper_source or 'none'}): starts "
          f"{'open' if demo.gripper_at(0) == 1 else 'closed' if demo.gripper_at(0) == 0 else '-'}"
          + "".join(f", {'opens' if g else 'closes'} at {t:.1f} s" for t, g in events))
    too_fast = []
    if jv.max() > args.max_joint_vel:
        too_fast.append(f"joint speed {jv.max():.2f} > {args.max_joint_vel:g} rad/s")
    if tv > args.max_tcp_vel:
        too_fast.append(f"end-effector speed {tv:.2f} > {args.max_tcp_vel:g} m/s")
    if too_fast:
        safe = min(args.max_joint_vel / max(demo.joint_vel().max(), 1e-9),
                   args.max_tcp_vel / max(demo.tcp_vel(), 1e-9))
        raise SystemExit(f"refusing: {'; '.join(too_fast)} at {args.speed:g}x. "
                         f"Use --speed {np.floor(safe * 100) / 100:g} or lower.")
    if args.dry_run:
        print("dry run: checks passed; nothing sent to the robot")
        return

    from control.robot_client import RobotClient
    try:
        robot = RobotClient(args.url)
        cfg = robot.robot_config()
    except Exception:
        raise SystemExit(f"no robot server at {args.url}. Start one with a stiff controller:\n"
                         f"  ./scripts/start_all.sh --controller joint") from None
    controller, space = cfg.get("controller"), cfg.get("control_space") or robot.ctrl_space
    if controller == "fci_programming":
        raise SystemExit("the server runs fci_programming (zero stiffness): the arm cannot follow "
                         "a replay. Restart it with a stiff controller, e.g.\n"
                         "  ./scripts/start_all.sh --controller joint      # joint-space replay\n"
                         "  ./scripts/start_all.sh --controller policy     # cartesian replay")
    if space not in ("joint", "cartesian"):
        raise SystemExit(f"unknown control space {space!r} from the server")
    print(f"server controller: {controller} ({space} space) -> replaying "
          f"{'joint angles' if space == 'joint' else 'end-effector pose'}")

    log = StateLog(args.url)
    try:
        confirm("\nmove to the start pose?", args.yes)
        approach(robot, demo, space, args)
        confirm(f"\nplay {demo.duration / args.speed:.1f} s?", args.yes)
        t0 = play(robot, demo, space, args, log)
        tracking_report(demo, log, t0, args.speed)
    except KeyboardInterrupt:
        print("\n[stopped] no more targets sent; the arm holds its last target")
    except RuntimeError as e:
        print(f"\n[stopped] {e}")
    finally:
        log.close()


if __name__ == "__main__":
    main()
