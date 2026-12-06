"""Basic one-shot robot commands against a running robot_server.

    python -m control.control_basics --print_current_pose
    python -m control.control_basics --goto 0.55 0.0 0.25
    python -m control.control_basics --goto 0.55 0.0 0.25 --speed 0.1 --yes
    python -m control.control_basics --goto 0.55 0.0 0.25 --quat 1 0 0 0
    python -m control.control_basics --home

--home sends the arm to the server's home joint pose and opens the gripper.
That is config/home_pose.yaml, or config/tasks/<task>.yaml when the server was
started with --task. It works in either control
space. With --goto as well, it homes first.

Positions are the FINGERTIP in the robot base frame, in metres; quaternions
are xyzw. --goto keeps the current orientation unless --quat is given, moves
in a straight line at --speed, and blocks until it arrives.

--goto needs a server in cartesian control space. Both moves need nothing
else driving the arm: a running teleop or recorder will pull it straight back.
"""

import argparse

import numpy as np

from control.kinematics import EEF_BOUNDS
from control.robot_client import RobotClient


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:7000")
    p.add_argument("--print_current_pose", "--print-current-pose",
                   action="store_true", help="print the measured pose")
    p.add_argument("--home", action="store_true",
                   help="move to the home joint pose and open the gripper")
    p.add_argument("--goto", type=float, nargs=3, metavar=("X", "Y", "Z"),
                   help="move the fingertip to this base-frame position [m]")
    p.add_argument("--quat", type=float, nargs=4, metavar=("QX", "QY", "QZ", "QW"),
                   help="--goto: target fingertip orientation (default: keep current)")
    p.add_argument("--speed", type=float, default=0.05, help="--goto: speed [m/s]")
    p.add_argument("--yes", "-y", action="store_true",
                   help="--home / --goto: skip the confirmation prompt")
    p.add_argument("--force", action="store_true",
                   help="--goto: allow a target outside the teleop workspace limits")
    args = p.parse_args()
    if not (args.print_current_pose or args.home or args.goto is not None):
        p.error("nothing to do: pass --print_current_pose, --home and/or "
                "--goto X Y Z")
    return args


def fmt(values, digits=4):
    return "[" + ", ".join(f"{v:+.{digits}f}" for v in values) + "]"


def print_pose(robot, title="Current pose"):
    state = robot.get_state()
    tip = state.fingertip_pose
    rpy = tip.orientation.as_euler("XYZ", degrees=True)
    print(f"{title} (robot base frame)")
    print(f"  fingertip position [m]    {fmt(tip.position)}")
    print(f"  fingertip quat xyzw       {fmt(tip.orientation.as_quat())}")
    print(f"  fingertip euler XYZ [deg] {fmt(rpy, 2)}")
    print(f"  end-effector position [m] {fmt(state.ee_position)}")
    print(f"  end-effector quat xyzw    {fmt(state.ee_quat_xyzw)}")
    print(f"  joints [rad]              {fmt(state.joint_values)}")
    if state.gripper_value is not None:
        print(f"  gripper                   {state.gripper_value:.3f}  (1 = open)")
    return state


def goto(robot, args):
    target = np.asarray(args.goto, dtype=np.float64)

    outside = [f"{axis}={target[i]:+.3f} not in [{lo}, {hi}]"
               for i, (axis, (lo, hi)) in enumerate(EEF_BOUNDS.items())
               if not lo <= target[i] <= hi]
    if outside and not args.force:
        raise SystemExit("target is outside the workspace limits teleop uses "
                         f"({'; '.join(outside)}). Pass --force to go anyway.")

    ctrl_space = robot.ctrl_space
    if ctrl_space not in (None, "cartesian"):
        raise SystemExit(f"--goto needs a cartesian server; this one is in "
                         f"'{ctrl_space}' space.")

    tip = robot.get_state().fingertip_pose
    start = np.asarray(tip.position, dtype=np.float64)
    if args.quat is None:
        quat = tip.orientation.as_quat()
    else:
        quat = np.asarray(args.quat, dtype=np.float64)
        norm = np.linalg.norm(quat)
        if norm < 1e-6:
            raise SystemExit("--quat must not be all zeros")
        quat = quat / norm

    distance = float(np.linalg.norm(target - start))
    print(f"from  {fmt(start)}")
    print(f"to    {fmt(target)}   quat xyzw {fmt(quat)}"
          f"{'' if args.quat else '  (current orientation)'}")
    print(f"      {1e3 * distance:.0f} mm at {args.speed} m/s, "
          f"about {distance / max(args.speed, 1e-6):.1f} s")
    if outside:
        print(f"      WARNING outside workspace limits: {'; '.join(outside)}")

    if not args.yes and input("Move the robot? [y/N] ").strip().lower() not in ("y", "yes"):
        print("not moved")
        return

    result = robot.goto(target, quat, use_move_to=True, speed=args.speed)
    if result.get("paused"):
        print("The server is paused, so the move was ignored. Resume it and retry.")
        return
    reached = np.asarray(robot.get_state().fingertip_pose.position, dtype=np.float64)
    print(f"now   {fmt(reached)}   "
          f"({1e3 * np.linalg.norm(reached - target):.1f} mm from target)")


def home(robot, args):
    if robot.is_paused:
        raise SystemExit("The server is paused; resume it before homing.")
    start = robot.get_state()
    print(f"from  {fmt(start.fingertip_pose.position)}   "
          f"joints {fmt(start.joint_values)}")
    task = robot.health().get("task")
    source = (f"config/tasks/{task}.yaml, task '{task}'" if task
              else "config/home_pose.yaml")
    print(f"to    the home joint pose ({source}, as loaded when the server "
          "started); the gripper opens")
    if not args.yes and input("Home the robot? [y/N] ").strip().lower() not in ("y", "yes"):
        print("not moved")
        return False
    robot.home()
    state = robot.get_state()
    print(f"now   {fmt(state.fingertip_pose.position)}   "
          f"joints {fmt(state.joint_values)}")
    return True


def main():
    args = parse_args()
    robot = RobotClient(args.url)
    if args.print_current_pose:
        print_pose(robot)
    if args.home:
        if args.print_current_pose:
            print()
        if not home(robot, args) and args.goto is not None:
            raise SystemExit("homing was declined, so --goto was skipped")
    if args.goto is not None:
        if args.print_current_pose or args.home:
            print()
        goto(robot, args)


if __name__ == "__main__":
    main()
