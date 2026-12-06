"""The single source of truth for the robot's home pose, and the tool that sets it.

Recording the arm's current pose as home:

    python -m control.home_pose              # show old vs new, then confirm
    python -m control.home_pose --show       # compare only, change nothing
    python -m control.home_pose --yes        # no prompt

Per-task home poses live in ``config/tasks/<task>.yaml`` and are selected at
bring-up with ``./scripts/start_all.sh --task <task>``:

    python -m control.home_pose --task pod_insertion          # capture for a task
    python -m control.home_pose --task pod_insertion --show   # compare only
    python -m control.home_pose --list-tasks

The reader and the writer live together deliberately: they are two halves of
one concern, and splitting them meant two files that could only ever change
in lockstep.

Everything that needs a home configuration reads it from
``config/home_pose.yaml`` through this module: control/robot_server.py,
and the deploy scripts. Previously the pose
was duplicated as hardcoded literals in several places, which drift apart
silently -- and a wrong home pose means the arm moves somewhere unexpected.

Deliberately dependency-light: yaml and the standard library only. No ROS, no
torch. control/pink_ik_server.py reaches this (via diffusion_constants) from
the ROS-free `pink_solver` environment.
"""

import datetime
import json
import re
import shutil
from pathlib import Path

import yaml

HOME_POSE_FILE = Path(__file__).resolve().parent.parent / "config" / "home_pose.yaml"
# One YAML per task: config/tasks/<task>.yaml. Holds that task's home pose,
# and is the place for any other per-task setting added later.
TASKS_DIR = HOME_POSE_FILE.parent / "tasks"
N_JOINTS = 7

# Used only when the file is missing or unreadable. Matches the Franka "ready"
# pose that crisp_py's FrankaConfig ships.
FALLBACK_HOME = [0.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854]


class HomePoseError(RuntimeError):
    """config/home_pose.yaml exists but could not be used."""


def _read(path: Path | None = None) -> dict:
    path = path or HOME_POSE_FILE
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text()) or {}


def _validate(values, what: str) -> list[float]:
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError) as e:
        raise HomePoseError(f"{what}: not a list of numbers ({e})") from e
    if len(out) != N_JOINTS:
        raise HomePoseError(f"{what}: expected {N_JOINTS} joint values, got {len(out)}")
    return out


def load_home_config(name: str | int | None = None,
                     path: Path | None = None,
                     strict: bool = False) -> list[float]:
    """Home joint configuration in radians.

    Args:
        name: None for the primary pose, or a key under ``poses:`` for an
              alternate (e.g. 1, matching deploy/example.py's --home-pos).
        strict: raise on a bad file instead of falling back.
    """
    path = path or HOME_POSE_FILE
    try:
        data = _read(path)
        if not data:
            raise HomePoseError(f"{path} not found")
        if name is None:
            values = data.get("home_config")
            if values is None:
                raise HomePoseError("no 'home_config' key")
            return _validate(values, "home_config")
        poses = data.get("poses") or {}
        # YAML parses a bare `1:` key as an int, while callers pass either 1 or
        # "1". Normalise both sides rather than matching on one spelling.
        by_str = {str(k): v for k, v in poses.items()}
        key = str(name)
        if key not in by_str:
            raise HomePoseError(
                f"no pose named {key!r} under 'poses' "
                f"(have: {sorted(by_str) or 'none'})")
        return _validate(by_str[key], f"poses.{key}")
    except HomePoseError:
        if strict:
            raise
        print(f"[home_pose] {path.name}: falling back to the built-in pose")
        return list(FALLBACK_HOME)


def task_file(task: str) -> Path:
    """Path of a task's config file. Rejects names that are not plain slugs."""
    task = str(task)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", task):
        raise HomePoseError(
            f"bad task name {task!r}: use letters, digits, '_' and '-' only")
    return TASKS_DIR / f"{task}.yaml"


def available_tasks() -> list[str]:
    """Names of the tasks that have a config file."""
    return sorted(p.stem for p in TASKS_DIR.glob("*.yaml"))


def load_task_home(task: str) -> list[float]:
    """Home joint configuration of a task, in radians.

    Always strict: a mistyped task name must stop bring-up, not send the arm
    to some other pose.
    """
    path = task_file(task)
    if not path.exists():
        raise HomePoseError(
            f"no config for task {task!r} ({path}). Known tasks: "
            f"{', '.join(available_tasks()) or 'none'}. Capture one with: "
            f"python -m control.home_pose --task {task}")
    values = _read(path).get("home_config")
    if values is None:
        raise HomePoseError(f"{path}: no 'home_config' key")
    return _validate(values, f"{path.name}: home_config")


def load_task_setting(task: str, key: str, default=None):
    """One top-level key of a task's config file, unvalidated."""
    return _read(task_file(task)).get(key, default)


# Largest feedforward force accepted per axis [N]. The force is there to cancel
# a few hundred grams of unmodelled payload, so anything larger is a typo.
MAX_FEEDFORWARD_FORCE = 10.0


def load_task_feedforward_force(task: str) -> list[float]:
    """A task's constant feedforward force [fx, fy, fz] in N, base frame.

    The Cartesian controller adds it on top of the impedance law, which
    cancels a constant load such as payload weight the Franka does not know
    about. Zeros when the task file has no ``feedforward_force`` key.
    """
    path = task_file(task)
    values = _read(path).get("feedforward_force")
    if values is None:
        return [0.0, 0.0, 0.0]
    return validate_feedforward_force(values, f"{path.name}: feedforward_force")


def validate_feedforward_force(values, what: str = "feedforward_force") -> list[float]:
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError) as e:
        raise HomePoseError(f"{what}: not a list of numbers ({e})") from e
    if len(out) != 3:
        raise HomePoseError(f"{what}: expected [fx, fy, fz], got {len(out)} values")
    if any(v != v or abs(v) > MAX_FEEDFORWARD_FORCE for v in out):
        raise HomePoseError(
            f"{what}: {out} exceeds the {MAX_FEEDFORWARD_FORCE:g} N per-axis limit")
    return out


def home_cartesian(home: list[float]) -> dict | None:
    """Where a home joint pose puts the gripper, in the robot base frame:
    fingertip (the frame --goto and the policies use) and fr3_hand_tcp, in
    metres, by forward kinematics of the URDF. None if the kinematics cannot be
    loaded -- imported lazily so this module stays dependency-light."""
    try:
        import numpy as np
        from scipy.spatial.transform import Rotation

        from control.kinematics import fingertip_offset_matrix
        from control.projection import Chain

        T_ee = Chain.from_urdf().fk(home)
        T_tip = T_ee @ fingertip_offset_matrix()
    except Exception:
        return None
    r4 = lambda v: [round(float(x), 4) for x in np.asarray(v).ravel()]
    return {"fingertip_xyz": r4(T_tip[:3, 3]),
            "fingertip_quat_xyzw": r4(Rotation.from_matrix(T_tip[:3, :3]).as_quat()),
            "ee_xyz": r4(T_ee[:3, 3]),
            "note": "robot base frame, metres; forward kinematics of home_config "
                    "(fingertip is what control.control_basics --goto takes)"}


def save_task_home(task: str, home: list[float],
                   time_to_home: float | None = None,
                   backup: bool = True) -> Path:
    """Write a task's home pose, keeping any other keys already in its file."""
    path = task_file(task)
    home = _validate(home, "home_config")
    data = _read(path)
    if backup and path.exists():
        shutil.copy2(path, path.with_suffix(".yaml.bak"))
    data["home_config"] = home
    if time_to_home is not None:
        data["time_to_home"] = float(time_to_home)
    data.setdefault("time_to_home", 5.0)
    cart = home_cartesian(home)
    if cart:
        data["home_cartesian"] = cart
    else:
        data.pop("home_cartesian", None)        # would describe the old pose
    data["captured_at"] = datetime.date.today().isoformat()
    data["captured_from"] = "/joint_states"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Task config: {task}\n"
              "#\n"
              "# home_config is this task's home joint pose in radians, joints 1-7.\n"
              f"# Select it at bring-up:  ./scripts/start_all.sh --task {task}\n"
              f"# Recapture it:           python -m control.home_pose --task {task}\n")
    path.write_text(header + yaml.safe_dump(data, sort_keys=False))
    return path


def load_time_to_home(default: float = 5.0, path: Path | None = None) -> float:
    try:
        return float(_read(path).get("time_to_home", default))
    except Exception:
        return default


def available_poses(path: Path | None = None) -> list[str]:
    """Names of the alternate poses, if any."""
    try:
        return sorted(str(k) for k in (_read(path).get("poses") or {}))
    except Exception:
        return []


def save_home_config(home: list[float],
                     time_to_home: float = 5.0,
                     poses: dict | None = None,
                     path: Path | None = None,
                     backup: bool = True) -> Path:
    """Write the pose file, preserving any alternates already in it."""
    path = path or HOME_POSE_FILE
    home = _validate(home, "home_config")

    if poses is None:
        poses = (_read(path).get("poses") or {})

    if backup and path.exists():
        shutil.copy2(path, path.with_suffix(".yaml.bak"))

    lines = [
        "# Home joint configuration for the Franka, in radians, joints 1-7.",
        "#",
        "# THE single source of truth for the home pose. Read through",
        "# control/home_pose.py by robot_server.py and DPEvalConfig, so there",
        "# is exactly one place to change it.",
        "#",
        "# Recapture the arm's current pose with:",
        "#     python -m control.home_pose",
        "home_config:",
    ]
    lines += [f"  - {v!r}" for v in home]
    lines += ["", "# Seconds allowed for the homing trajectory.",
              f"time_to_home: {float(time_to_home)}"]
    cart = home_cartesian(home)
    if cart:
        lines += ["", "# Where home_config puts the gripper (informational; home is the joints).",
                  "home_cartesian:"]
        lines += [f"  {k}: {json.dumps(v)}" for k, v in cart.items()]   # JSON is valid YAML
    if poses:
        lines += ["", "# Alternate poses, selected by deploy/example.py --home-pos.", "poses:"]
        for key in sorted(poses):
            lines.append(f"  {key}:")
            lines += [f"    - {float(v)!r}" for v in poses[key]]
    lines += ["", "# Provenance, so a surprising pose can be traced.",
              f'captured_at: "{datetime.date.today().isoformat()}"',
              'captured_from: "/joint_states"', ""]
    path.write_text("\n".join(lines))
    return path


# ---------------------------------------------------------------------------
# CLI: record the arm's current pose as home
#
# Reads /joint_states directly, so it works whether or not the robot server is
# running. ROS imports stay inside the CLI so the loader above remains
# dependency-light -- pink_ik_server reaches it from the ROS-free pink_solver
# environment.
# ---------------------------------------------------------------------------
import time

FR3_JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]


def read_current_joints(timeout: float = 15.0) -> list[float] | None:
    """Current fr3 joint positions from /joint_states, or None on timeout."""
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = Node("set_home_capture")
    captured: dict = {}

    def cb(msg: JointState):
        by_name = dict(zip(msg.name, msg.position))
        if all(j in by_name for j in FR3_JOINTS):
            captured["q"] = [float(by_name[j]) for j in FR3_JOINTS]

    node.create_subscription(JointState, "/joint_states", cb, 10)
    deadline = time.time() + timeout
    while "q" not in captured and time.time() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    return captured.get("q")


def fmt(q) -> str:
    return "[" + ", ".join(f"{v:+.4f}" for v in q) + "]"


def fmt_xyz(q) -> str:
    """Fingertip xyz of a joint pose, as --goto takes it, or '' if unknown."""
    c = home_cartesian(q) if q else None
    return "  fingertip xyz " + " ".join(f"{v:.4f}" for v in c["fingertip_xyz"]) if c else ""


def main():
    import argparse
    import sys

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yes", "-y", action="store_true", help="skip the confirmation")
    p.add_argument("--show", action="store_true", help="print poses, change nothing")
    p.add_argument("--time-to-home", type=float, default=None,
                   help="seconds allowed for the homing trajectory "
                        "(default: keep the stored value, else 5.0)")
    p.add_argument("--task", default=None, metavar="NAME",
                   help="capture into config/tasks/NAME.yaml instead of the "
                        "default home pose")
    p.add_argument("--list-tasks", action="store_true",
                   help="list the tasks that have a config, then exit")
    args = p.parse_args()

    if args.list_tasks:
        for name in available_tasks():
            q = load_task_home(name)
            print(f"{name:24s} {fmt(q)}{fmt_xyz(q)}")
        if not available_tasks():
            print(f"no task configs in {TASKS_DIR}")
        return

    if args.task is not None:
        try:
            target = task_file(args.task)
            stored = load_task_home(args.task) if target.exists() else None
        except HomePoseError as e:
            print(e)
            sys.exit(2)
        print(f"task        : {args.task}  ({target})")
    else:
        target = HOME_POSE_FILE
        stored = load_home_config()
    print(f"stored home : {fmt(stored) if stored else '(none yet)'}{fmt_xyz(stored)}")

    current = read_current_joints()
    if current is None:
        print("\nCould not read /joint_states. Is the robot driver running?")
        sys.exit(2)
    print(f"current pose: {fmt(current)}{fmt_xyz(current)}")

    if args.show:
        return
    if stored is not None:
        delta = max(abs(a - b) for a, b in zip(current, stored))
        print(f"largest change: {delta:.4f} rad ({delta * 57.2958:.2f} deg)")

    if not args.yes:
        print(f"\nWrite the current pose to {target.relative_to(target.parents[2])}?")
        if input("  [y/N] ").strip().lower() not in ("y", "yes"):
            print("  unchanged")
            return

    if args.task is not None:
        save_task_home(args.task, current, time_to_home=args.time_to_home)
        print(f"  wrote {target}")
        print(f"  use it with: ./scripts/start_all.sh --task {args.task}")
        print("  a server already running keeps its old home until restarted")
        return

    save_home_config(current, time_to_home=(
        load_time_to_home() if args.time_to_home is None else args.time_to_home))
    print(f"  wrote {HOME_POSE_FILE}")
    alts = available_poses()
    if alts:
        print(f"  alternates preserved: {', '.join(alts)}")
    print("  restart the robot server for it to take effect")


if __name__ == "__main__":
    main()
