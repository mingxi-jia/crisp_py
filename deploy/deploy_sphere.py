#!/usr/bin/env python3
"""Deploy the egoNPC sphere policy (party_host candy sort) on this robot.

    deploy/sphere/preprocess.py   frames, undistortion, the 224 squeeze, gripper
    deploy/sphere/policy.py       the client: requests, chunks, safety limits
    deploy/sphere/viz.py          projection onto the raw side frames
    deploy/sphere_policy_server.py  the model, on the GPU
    config/policy_deploy/<policy>.yaml          checkpoint, camera slots, table_z, limits
This file is the CLI and the control loop.

Bring-up
--------
1. Robot server, CARTESIAN space (cameras as in config/cameras.yaml, the rig's
   one camera setup: 848x480 colour + IR, shrunk to 480x270 here):

       ./scripts/start_all.sh --controller policy

2. Policy server (same machine is fine; ~45 ms per inference on a 4090):

       python -m deploy.sphere_policy_server

3. Check the geometry with the arm still. Writes images to --out:

       python -m deploy.deploy_sphere --check-geometry

   The table must come out at z = 0 in W from both side cameras, the two
   clouds must agree, and the drawn TCP axes must sit on the gripper in both
   side views. If any of that is off, the policy's view of the scene is off
   by the same amount.

4. Dry run, no motion -- infers and draws the plan on the side views:

       python -m deploy.deploy_sphere --dry-run --max-steps 30

5. Live, slowly, hand on the stop:

       python -m deploy.deploy_sphere --speed-scale 0.3 --max-steps 100

Keys (live runs)
----------------
A live run does not start moving on its own. Keys are read from the terminal
this script runs in (deploy/rollout_prompt.py), so the terminal needs focus:

    launch  ->  READY  --r-->  rollout  --r-->  label window  ->  home  ->  READY  --r--> ...

    r        in READY: start a rollout (a new rollouts/<task>/<title>_NNN/ each time)
             in a rollout: end it; the arm holds its last target
    q        in READY: quit
    Ctrl+C   quit from anywhere, without homing

The label window opens after every rollout, whatever ended it (r, --max-steps,
a stale camera, a refused action), before the arm homes: s success, f failure,
t type a note, Enter save. The label goes into the rollout's rollout.json as
"review", where deploy/rollout_review.py shows it and can change it.

--home homes once at start-up, while the depth model loads. --no-wait is the
old behaviour: one rollout straight away, then exit. A --dry-run never waits.

Other policies
--------------
A policy with the same inputs gets its own config; pass it to BOTH processes
(they refuse to run if the tasks differ):

    python -m deploy.sphere_policy_server --config config/policy_deploy/candy_cotrain_setfrz.yaml
    python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_setfrz.yaml --dry-run --max-steps 30

A pi0.5 finetune that outputs absolute poses in the same frame runs on this
loop too, with its own server in openpi's venv:

    third_party/openpi/.venv/bin/python -m deploy.pi05_finetune_server --config config/policy_deploy/pi05_candy_human.yaml
    python -m deploy.deploy_sphere --config config/policy_deploy/pi05_candy_human.yaml --dry-run --max-steps 30

Camera-drop tests
-----------------
--instruction "put the candy in the bowl" sets the task text for this run only (the
server tokenizes it per request, so it needs no restart). Without it the server's
default is used: its config's `instruction:` / its own --instruction, else the
checkpoint's fixed training instruction. Checkpoints trained on per-episode
instructions (DROID / RH20T pretraining) have no fixed one and need one of these.

--drop-cameras masks cameras inside the model; they keep streaming, so table_z
and the preflight checks stay the same across conditions:

    python -m deploy.deploy_sphere --drop-cameras inhand            # side cameras only
    python -m deploy.deploy_sphere --drop-cameras cam1 agentview    # wrist only
    python -m deploy.deploy_sphere --drop-cameras cam1              # cam3 + wrist

Training dropped the wrist camera, or both side cameras together. One side
camera with the wrist was not a trained dropout mode, so a bad result there can
mean the input is unfamiliar rather than that the camera is needed.

FFS depth (the pod policies)
---------------------------
A config with `side_depth: ffs` was trained on Fast-FoundationStereo depth from
the side cameras' IR pairs, not on the D455's own depth. The robot server
streams 848x480 colour + IR (config/cameras.yaml), and this process runs FFS on
every inference (deploy/sphere/ffs_depth.py; ~40 ms per camera on the 4090):

    ./scripts/start_all.sh --controller policy --task pod_insertion --home
    python -m deploy.sphere_policy_server --config config/policy_deploy/pod_n38_setfrz.yaml
    python -m deploy.deploy_sphere --config config/policy_deploy/pod_n38_setfrz.yaml --check-geometry

Without the robot in the points
------------------------------
--mask-robot drops the side cameras' depth points that lie on the robot, placed
from the measured joints (deploy/sphere/robot_mask.py), before anything else
sees the depth. The policies here were trained WITH the arm in their clouds, so
this is an off-distribution test. Look at what it removes first:

    python -m deploy.deploy_sphere --config config/policy_deploy/pod_cotrain_setfrz.yaml --mask-robot --check-geometry
    python -m deploy.deploy_sphere --config ... --mask-robot --mask-robot-margin-mm 25
    python -m deploy.deploy_sphere --config ... --mask-robot --mask-robot-keep-fingers

A checkpoint TRAINED on masked depth (the candy "rmask" runs) has a `robot_mask:`
block in its config: the mask is then on without a flag, with the training's
robot model and margin. --no-mask-robot turns it off for a comparison.

Rollout videos
--------------
Every live rollout records the policy's cameras as MP4s (480x270, 15 fps,
what the policy sees) into rollouts/<task>/<title>_NNN/, with rollout.json
(checkpoint, config, args, how it ended) and frames.npz (per-frame time, TCP,
gripper, stale cameras). <title> defaults to the checkpoint's name; NNN counts
up per title from 001:

    python -m deploy.deploy_sphere --config config/policy_deploy/candy_cotrain_setfrz.yaml --home --title candy_left_bowl
    python -m deploy.deploy_sphere ... --no-video          # do not record
    python -m deploy.deploy_sphere ... --dry-run --video   # record a dry run too

Commanded vs measured
---------------------
Every live rollout also writes commands.csv into the rollout folder (into
--out with --no-video): the servo target in force against the measured TCP
pose, 50 rows a second, in deploy/debug_teleop_log.py's columns. --live-vis
opens the same rolling plot as `python -m deploy.debug_teleop_log --live-vis`:

    python -m deploy.deploy_sphere --config ... --home --live-vis
    python -m deploy.debug_teleop_plot rollouts/<task>/<title>_NNN/commands.csv --show

Waiting for the arm before each new chunk
-----------------------------------------
The arm lags its target under impedance control, so by default a new chunk is
predicted from an observation taken while the arm is still catching up.
--wait-reach holds the last target before every inference until the measured
TCP is within --reach-tol-mm / --reach-tol-deg of it:

    python -m deploy.deploy_sphere --config ... --wait-reach
    python -m deploy.deploy_sphere --config ... --wait-reach --reach-tol-mm 5 --reach-timeout 3

`--wait-reach step` waits after EVERY action instead, so each step of a chunk
starts from where the last one actually ended. The motion becomes stop-and-go
and the rollout several times slower:

    python -m deploy.deploy_sphere --config ... --wait-reach step

If the arm has not got there after --reach-timeout seconds (a steady offset
larger than the tolerance, or contact), it says so and infers anyway.

Step-by-step with a look at the input
-------------------------------------
--obs-preview serves a page (http://localhost:7014; open it yourself) that shows,
after every inference, the policy's input as sent (224 side RGB + depth, wrist
RGB, cam4 poses, gripper), the sphere the model builds at the wrist camera, and
the plan on the raw side views. The chunk is NOT executed until you press
Proceed or Space on that page; End rollout (or r in the terminal) ends the
rollout instead. Its auto-proceed box lets it run on while the page keeps updating:

    python -m deploy.deploy_sphere --config ... --home --obs-preview
    python -m deploy.deploy_sphere --config ... --dry-run --obs-preview   # step through a dry run

What the policy takes and gives
-------------------------------
Two side RGB-D cameras (cam1, cam3) + the wrist RGB (cam4), the wrist camera's
pose in W at the last two ticks, and the gripper command at those ticks. It
returns wrist-camera poses in W at the next ticks; this loop converts each to
a fr3_hand_tcp pose and servos to it, sub-stepped at --servo-hz so the
impedance controller does not see 133 ms jumps.
"""

import argparse
import os
import time

import numpy as np

from control.robot_client import RobotClient
from deploy.sphere import preprocess as pp
from deploy.sphere.policy import SpherePolicy, StaleCameraError, UnsafeActionError, resolve_dropped

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="a config/policy_deploy/*.yaml")
    p.add_argument("--url", default="http://localhost:7000", help="robot_server base URL")
    p.add_argument("--policy-host", default="localhost")
    p.add_argument("--policy-port", type=int, default=8001)
    p.add_argument("--table-z", type=float, default=None,
                   help="pin table_z [m] (default: config value, else estimated now)")
    p.add_argument("--rate", type=float, default=None, help="control tick [Hz] (default: the config's rate_hz)")
    p.add_argument("--servo-hz", type=float, default=None, help="sub-step rate between ticks")
    p.add_argument("--exec-steps", type=int, default=None,
                   help="steps of each chunk to execute, from action[1] (1..7)")
    p.add_argument("--speed-scale", type=float, default=None)
    p.add_argument("--max-step-m", type=float, default=None)
    p.add_argument("--max-step-rad", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=600, help="ticks; <= 0 runs until stopped")
    p.add_argument("--home", action="store_true",
                   help="home at start-up (the arm always homes after a rollout that r ended)")
    p.add_argument("--no-wait", action="store_true",
                   help="do not wait for r: run one rollout straight away and exit, with no label "
                        "window and no home afterwards")
    p.add_argument("--no-open", action="store_true",
                   help="do not open the gripper at the start (the policy assumes it starts open)")
    p.add_argument("--no-jpeg", action="store_true",
                   help="skip the JPEG q90 round trip the training images went through")
    p.add_argument("--drop-cameras", nargs="+", default=[], metavar="CAM",
                   help="mask these cameras in the policy input: cam1, agentview (or cam3), "
                        "inhand (or cam4); they must still be streaming")
    p.add_argument("--instruction", default=None,
                   help="this run's task text, sent with every request (overrides the server's default / the "
                        "checkpoint's fixed instruction); no server restart needed")
    p.add_argument("--dry-run", action="store_true", help="infer and draw, never move")
    p.add_argument("--check-geometry", action="store_true",
                   help="no policy: report table_z, cloud agreement, TCP projection, then exit")
    p.add_argument("--out", default=None,
                   help="directory for images / saved requests (default: a timestamped dir under /tmp)")
    p.add_argument("--save-obs", action="store_true",
                   help="save every request + response as npz in --out")
    p.add_argument("--draw-every", type=int, default=1,
                   help="dry run: draw the plan every Nth inference")
    o = p.add_argument_group("observation preview + step gate (deploy/sphere/obs_preview.py)")
    o.add_argument("--obs-preview", action="store_true",
                   help="serve a local page with the policy's input and its sphere after every inference, "
                        "and do not execute the chunk until Proceed (or Space) is pressed there")
    o.add_argument("--obs-preview-port", type=int, default=7014, help="--obs-preview: page port")
    o.add_argument("--obs-preview-host", default="127.0.0.1",
                   help="--obs-preview: bind address (0.0.0.0 lets other machines press Proceed)")
    m = p.add_argument_group("robot removed from the side depth (deploy/sphere/robot_mask.py)")
    m.add_argument("--mask-robot", action="store_true",
                   help="drop the side cameras' depth points that lie on the robot (arm, tool, gripper, "
                        "wrist camera), placed from the measured joints. Not a trained condition")
    m.add_argument("--mask-robot-margin-mm", type=float, default=15.0,
                   help="--mask-robot: also drop points this close to the robot's surface")
    m.add_argument("--no-mask-robot", action="store_true",
                   help="a config with a robot_mask block (trained on masked depth): send the depth unmasked "
                        "anyway. Not a trained condition")
    m.add_argument("--mask-robot-keep-fingers", action="store_true",
                   help="--mask-robot: leave the gripper's fingers, and what they hold, in the points")
    w = p.add_argument_group("wait for the arm before each new chunk")
    w.add_argument("--wait-reach", nargs="?", const="chunk", default=None, choices=["chunk", "step"],
                   help="hold the last target until the arm has reached it: 'chunk' (the default "
                        "when given without a value) before each inference, 'step' after every action")
    w.add_argument("--reach-tol-mm", type=float, default=10.0,
                   help="--wait-reach: position tolerance [mm]")
    w.add_argument("--reach-tol-deg", type=float, default=3.0,
                   help="--wait-reach: rotation tolerance [deg]")
    w.add_argument("--reach-timeout", type=float, default=2.0,
                   help="--wait-reach: give up waiting and infer anyway after this long [s]")
    c = p.add_argument_group("commanded vs measured log (deploy/command_log.py)")
    c.add_argument("--live-vis", action="store_true",
                   help="open the live commanded-vs-measured plot (deploy.debug_teleop_plot "
                        "--live-vis, as for teleop) on this rollout's commands.csv")
    c.add_argument("--window", type=float, default=10.0, help="--live-vis: seconds of history shown")
    c.add_argument("--log-hz", type=float, default=50.0, help="rows per second in commands.csv")
    v = p.add_argument_group("rollout video (deploy/rollout_video.py)")
    v.add_argument("--title", default=None,
                   help="video folder name: <video-dir>/<task>/<title>_NNN/ (default: the checkpoint's name)")
    v.add_argument("--no-video", action="store_true", help="do not record this rollout")
    v.add_argument("--video", action="store_true", help="also record a --dry-run")
    v.add_argument("--video-dir", default=os.path.join(REPO, "rollouts"),
                   help="where the per-task rollout folders go (default: <repo>/rollouts)")
    v.add_argument("--video-fps", type=float, default=15.0,
                   help="video frame rate (the cameras stream 15 fps)")
    return p.parse_args()


def describe_drop(conf, dropped) -> str:
    """One line for the console: what the policy sees, and whether training covered it."""
    if not dropped:
        return "cameras: all (no drop)"
    n_side = sum(c["name"] in dropped for c in conf["side_cameras"])
    return (f"cameras: DROPPED {' '.join(dropped)}"
            + ("  (NOTE: dropping one side camera was not a trained dropout mode)"
               if n_side == 1 and not conf.get("side_dropout_trained") else ""))


def save_run_info(path, args, policy, table_z, robot_mask=None):
    """The run's condition next to its output, so results cannot get mixed up."""
    import json

    info = {"dropped_cameras": list(policy.dropped), "table_z": table_z, "args": vars(args),
            "instruction": policy.instruction or policy.server_metadata.get("instruction"),
            "server": policy.server_metadata, "calib_hash": policy.calib_hash, "robot_mask": robot_mask}
    with open(path, "w") as f:
        json.dump(info, f, indent=2, default=str)


def load_conf(path):
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------- preflight
RESTART = ("    ./scripts/start_all.sh --stop\n"
           "    ./scripts/start_all.sh --controller policy")


def needs_sensor_depth(conf) -> bool:
    """A policy trained on the D455's own depth (side_depth: sensor, the default).

    The rig's one camera setup (config/cameras.yaml) streams no sensor depth --
    depth comes from FFS on the IR pair -- so such a policy cannot run on it.
    """
    return conf.get("side_depth", "sensor") != "ffs"


SENSOR_DEPTH_UNSUPPORTED = (
    "this policy was trained on the D455's own depth at the cameras' native 480x270 "
    "(side_depth: sensor -- the old party_host camera setup). The rig now runs one camera "
    "setup, config/cameras.yaml: 848x480 colour + IR with no sensor depth, depth made by "
    "FFS. Run a side_depth: ffs policy, or re-prep this one's data with FFS depth.")


def make_get_obs(robot, conf):
    """The full-observation call for this policy: the server's own RGB-D, or
    (side_depth: ffs) colour + FFS depth made from the IR pairs on this side."""
    if conf.get("side_depth", "sensor") != "ffs":
        return lambda: robot.get_obs(include_depth=True)
    from deploy.sphere.ffs_depth import FfsObsSource

    print("loading Fast-FoundationStereo for the side cameras' depth ...")
    try:
        source = FfsObsSource(robot, conf)
    except (RuntimeError, FileNotFoundError) as e:
        raise SystemExit(f"FFS depth: {e}\nRestart the robot server (cameras from config/cameras.yaml):\n"
                         + RESTART)
    source.get_obs()      # the first FFS call compiles its kernels; keep that out of the control loop
    return source.get_obs


def check_cameras(obs, conf):
    if needs_sensor_depth(conf):
        raise SystemExit(SENSOR_DEPTH_UNSUPPORTED)
    names = [c["name"] for c in conf["side_cameras"]] + [conf["wrist_camera"]["name"]]
    problems = []
    for n in names:
        rgb = obs.rgb(n)
        if rgb is None:
            problems.append(f"{n}: no colour frame")
        elif rgb.shape[:2] != (270, 480):
            problems.append(f"{n}: {rgb.shape[1]}x{rgb.shape[0]}, expected 480x270")
    for c in conf["side_cameras"]:
        if obs.rgb(c["name"]) is not None and obs.depth(c["name"]) is None:
            problems.append(f"{c['name']}: no depth")
    if problems:
        raise SystemExit(
            "camera problems:\n  " + "\n  ".join(problems) + "\n"
            f"Cameras with frames: {obs.ready_cameras or 'none'}.\n"
            "Restart the robot server (cameras from config/cameras.yaml):\n" + RESTART)


def estimate_table_z(obs, policy: SpherePolicy) -> tuple[float, list[float]]:
    """table_z from all side cameras together (as the prep did) and from each alone."""
    depths, Ks = [], []
    for name, prep in zip(policy.side_names, policy.side_prep):
        depths.append(prep.depth_mm(obs.depth(name)))
        Ks.append(prep.K)
    per = [pp.table_height([d], [K], [E]) for d, K, E in zip(depths, Ks, policy.E_base_side)]
    both = pp.table_height(depths, Ks, policy.E_base_side)
    return both, per


def resolve_table_z(args, conf, obs, policy) -> float:
    both, per = estimate_table_z(obs, policy)
    names = policy.side_names
    print("table_z estimate: " + ", ".join(f"{n} {z:+.4f}" for n, z in zip(names, per))
          + f", together {both:+.4f} m")
    tol = float(conf.get("table_z_cam_tol", 0.015))
    max_abs = float(conf.get("table_z_max_abs", 0.05))
    pinned = args.table_z if args.table_z is not None else conf.get("table_z")
    if not np.isfinite(both) or not all(np.isfinite(per)):
        if pinned is None:
            raise SystemExit("table_z: too few table points to estimate it; pass --table-z")
        print("  WARNING: estimate failed; using the pinned value")
        return float(pinned)
    spread = max(per) - min(per)
    if spread > tol:
        msg = (f"table_z: the side cameras disagree by {spread * 1000:.1f} mm "
               f"(limit {tol * 1000:.0f} mm). A camera has moved or the calibration is stale.")
        if pinned is None:
            raise SystemExit(msg + " Fix that, or pass --table-z to override.")
        print("  WARNING: " + msg)
    if pinned is not None:
        if abs(float(pinned) - both) > tol:
            print(f"  WARNING: pinned table_z {float(pinned):+.4f} is "
                  f"{abs(float(pinned) - both) * 1000:.1f} mm from the estimate")
        return float(pinned)
    if abs(both) > max_abs:
        raise SystemExit(f"table_z {both:+.4f} m is beyond +-{max_abs} m: this rig's base sits "
                         f"on the table. Check the depth and calibration, or pass --table-z.")
    return both


def out_dir(args) -> str:
    d = args.out or os.path.join("/tmp", "sphere_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------- geometry
def check_geometry(obs, policy: SpherePolicy, conf, out: str):
    """Static checks of everything the policy's geometry depends on."""
    from scipy.spatial import cKDTree

    from deploy.sphere import viz

    C = pp.load_calib(policy.calib_path)
    clouds, cloud_names = [], policy.side_names
    for name, prep, E_W in zip(policy.side_names, policy.side_prep, policy.E_W_side):
        d = prep.depth(obs.depth(name))
        pts = viz.backproject(d, prep.K, E_W)
        ws = np.array(policy.server_metadata.get("workspace") or [[-0.3, -0.9, -0.03], [1.3, 0.9, 1.0]])
        inside = np.all((pts >= ws[0]) & (pts <= ws[1]), axis=1)
        pts = pts[inside]
        clouds.append(pts)
        near = pts[np.hypot(pts[:, 0], pts[:, 1]) < 1.2]
        h, e = np.histogram(near[:, 2], bins=np.arange(-0.2, 0.5001, 0.01))
        print(f"  {name}: {len(pts)} points in the policy workspace; densest z-bin "
              f"{e[np.argmax(h)] + 0.005:+.3f} m in W (the table should be at 0)")
    for i in range(len(clouds)):
        for j in range(i + 1, len(clouds)):
            if not (len(clouds[i]) and len(clouds[j])):
                continue
            dist, _ = cKDTree(clouds[j]).query(clouds[i], distance_upper_bound=0.05)
            ok = np.isfinite(dist)
            if ok.any():
                print(f"  cloud agreement ({cloud_names[i]} -> {cloud_names[j]}): median "
                      f"{np.median(dist[ok]) * 1000:.1f} mm over the {ok.mean() * 100:.0f}% of points "
                      f"with a neighbour within 5 cm (a nearest-point distance, so it includes "
                      f"sampling spacing; not directly comparable to fit_cam1's ICP residual)")

    T_tcp = policy.tcp_T(obs)
    T_cam4_base = T_tcp @ policy.T_tcp_cam4
    for c in conf["side_cameras"]:
        img = viz.draw_tool_axis(obs.rgb(c["name"]), C[c["calibration"]], T_tcp, policy.T_tcp_tip)
        img = viz.draw_axes(img, C[c["calibration"]], T_cam4_base, length=0.03)
        path = os.path.join(out, f"geometry_{c['name']}.png")
        viz.save_rgb(path, img)
        print(f"  wrote {path}  (flange magenta, TCP yellow, modelled fingertip red; "
              f"wrist-camera axes 3 cm)")
    np.savez_compressed(os.path.join(out, "geometry_clouds_W.npz"),
                        **{n: c for n, c in zip(cloud_names, clouds)})


def write_robot_mask_views(obs, robot_mask, out: str):
    """What --mask-robot removes, tinted red on each side view: it should cover the robot and nothing else."""
    from deploy.sphere import viz
    from deploy.sphere.robot_mask import overlay

    for name in robot_mask.cams:
        frame = obs.cameras.get(name)
        if frame is None or frame.depth is None:
            continue
        mask = robot_mask.mask(name, frame.depth, obs.joint_values, obs.gripper_value)
        path = os.path.join(out, f"robot_mask_{name}.png")
        viz.save_rgb(path, overlay(frame.rgb, mask))
        print(f"  wrote {path}  (red = depth removed, {robot_mask.last[name] * 100:.0f}% of this camera's depth)")


def plan_images(obs, policy: SpherePolicy, conf) -> dict:
    """The last plan's TCP path on each raw side frame: {camera: RGB}."""
    from deploy.sphere import viz

    plan = policy.last_plan_W
    if plan is None:
        return {}
    C = pp.load_calib(policy.calib_path)
    tcp = np.stack([policy.tcp_from_action(a)[:3, 3] for a in plan])
    images = {}
    for c in conf["side_cameras"]:
        if obs.rgb(c["name"]) is None:      # a dropped camera may go stale without stopping the run
            continue
        img = viz.draw_path(obs.rgb(c["name"]), C[c["calibration"]], tcp[1:9], color=(0, 255, 0))
        images[c["name"]] = viz.draw_path(img, C[c["calibration"]], tcp[9:], color=(255, 160, 0))
    return images


def draw_plan(obs, policy: SpherePolicy, conf, out: str, tag: str):
    from deploy.sphere import viz

    for name, img in plan_images(obs, policy, conf).items():
        viz.save_rgb(os.path.join(out, f"plan_{tag}_{name}.png"), img)


# ---------------------------------------------------------------- motion
def servo_toward(robot, start_T, goal_pos, goal_quat, n_sub, t0, period, sent=None):
    """Linear position + slerp from start_T to the goal over one tick.
    sent(pos, quat, reply) is called after every target sent to the robot."""
    from scipy.spatial.transform import Rotation, Slerp

    rots = Rotation.from_matrix(np.stack([start_T[:3, :3], Rotation.from_quat(goal_quat).as_matrix()]))
    slerp = Slerp([0.0, 1.0], rots)
    p0 = start_T[:3, 3]
    for k in range(1, n_sub + 1):
        s = k / n_sub
        pos = p0 + s * (goal_pos - p0)
        quat = slerp([s])[0].as_quat()
        reply = robot.servo(pos, quat, fingertip=False)
        if sent is not None:
            sent(pos, quat, reply)
        wait = t0 + period * s - time.perf_counter()
        if wait > 0:
            time.sleep(wait)


def reach_error(T_meas, T_target) -> tuple[float, float]:
    """(position error [mm], rotation error [deg]) of a measured TCP pose."""
    from scipy.spatial.transform import Rotation

    pos = 1e3 * float(np.linalg.norm(T_meas[:3, 3] - T_target[:3, 3]))
    rot = float(np.degrees(np.linalg.norm(
        Rotation.from_matrix(T_meas[:3, :3].T @ T_target[:3, :3]).as_rotvec())))
    return pos, rot


def wait_reached(get_T, T_target, tol_mm, tol_deg, timeout, poll_s=0.02,
                 clock=time.perf_counter, sleep=time.sleep):
    """Block until the measured TCP is within tolerance of T_target.

    Sends nothing: the server keeps holding the last target. Returns
    (reached, seconds waited, position error [mm], rotation error [deg]).
    """
    start = clock()
    while True:
        pos, rot = reach_error(get_T(), T_target)
        waited = clock() - start
        if pos <= tol_mm and rot <= tol_deg:
            return True, waited, pos, rot
        if waited >= timeout:
            return False, waited, pos, rot
        sleep(poll_s)


def start_home(url):
    """Home in a thread, on its own connection, so start-up loading overlaps the move.
    Returns finish(): waits for the home and raises whatever it raised."""
    import threading

    failure = []

    def run():
        try:
            RobotClient(url).home()
        except BaseException as e:      # reported by finish(), on the main thread
            failure.append(e)

    thread = threading.Thread(target=run, name="home")
    thread.start()

    def finish():
        thread.join()
        if failure:
            raise failure[0]
    return finish


def run_rollout(args, conf, robot, policy, get_obs, out, table_z, rate, n_sub, keys=None, episode=1,
                preview=None):
    """One rollout, from opening the gripper to closing its video and command log.

    With `keys`, an r pressed in the terminal ends it ("reset by user").
    With `preview` (--obs-preview), every new chunk waits for Proceed on the page.
    Returns (how it ended, the JSON file its label belongs in).
    """
    period = 1.0 / rate
    if not args.no_open and not args.dry_run:
        robot.set_gripper(1.0)
    prev_gripper = 1.0 if not args.no_open else None
    policy.reset(gripper=1.0 if prev_gripper is None else prev_gripper)

    recorder = start_video(args, conf, policy, out, table_z, rate)
    label_path = (os.path.join(recorder.dir, "rollout.json") if recorder is not None
                  else os.path.join(out, f"rollout_{episode:03d}.json"))
    # Commanded vs measured pose, always: next to the videos when there are
    # any, else in --out. A dry run sends no commands, so it has nothing to log.
    cmd_log = None
    if not args.dry_run:
        from deploy.command_log import CommandLog
        cmd_path = (os.path.join(recorder.dir, "commands.csv") if recorder is not None
                    else os.path.join(out, "commands.csv" if episode == 1 else f"commands_{episode:03d}.csv"))
        cmd_log = CommandLog(args.url, cmd_path, hz=args.log_hz,
                             live_vis=args.live_vis, window=args.window).start()
        print(f"command log: {cmd_log.path}")
    ended = "max_steps"
    step = 0
    n_start = policy.n_inferences
    last_T = None
    reach_waits, reach_timeouts, reach_wait_s = 0, 0, 0.0
    try:
        while args.max_steps <= 0 or step < args.max_steps:
            if keys is not None and "r" in keys.poll():
                print("\n[r] rollout ended; the arm holds its last target")
                ended = "reset by user"
                break
            infer_now = policy.needs_inference
            wait_now = args.wait_reach == "step" or (args.wait_reach == "chunk" and infer_now)
            if wait_now and last_T is not None and not args.dry_run:
                # Before t0, so the wait does not eat into this tick's period.
                ok, waited, e_mm, e_deg = wait_reached(
                    lambda: policy.tcp_T(robot.get_state()), last_T,
                    args.reach_tol_mm, args.reach_tol_deg, args.reach_timeout)
                reach_waits += 1
                reach_wait_s += waited
                if not ok:
                    reach_timeouts += 1
                    print(f"  [wait-reach] not reached after {waited:.1f} s "
                          f"({e_mm:.1f} mm, {e_deg:.1f} deg from target); continuing anyway")
            t0 = time.perf_counter()
            if not infer_now and policy.wants_prev_wrist:     # the next tick infers and needs this tick's in-hand image
                from deploy.sphere.ffs_depth import small

                fr = robot.get_frames(cams=[policy.wrist_name], ir=[]).get(policy.wrist_name)
                policy.note_prev_wrist(None if fr is None else small(fr["rgb"]))
            obs = get_obs() if infer_now else robot.get_state()
            try:
                action = policy.predict_action(obs)
            except StaleCameraError as e:
                print(f"\n[STALE] {e}\n        stopping; the arm holds its last target")
                ended = f"stale camera: {e}"
                break
            except UnsafeActionError as e:
                print(f"\n[REFUSED] {e}\n        stopping; the arm holds its last target")
                ended = f"refused action: {e}"
                break

            if infer_now:
                n = policy.n_inferences
                if args.save_obs:
                    np.savez_compressed(os.path.join(out, f"req_{n:04d}.npz"),
                                        **policy.last_request,
                                        action=policy.last_response["action"],
                                        action_pred=policy.last_response["action_pred"],
                                        tcp_pos=obs.ee_position, tcp_quat=obs.ee_quat_xyzw,
                                        table_z=table_z)
                if args.dry_run and (n - 1) % max(1, args.draw_every) == 0:
                    draw_plan(obs, policy, conf, out, f"{n:04d}")
                g = policy.last_plan_W[1:1 + policy.exec_steps, 9]
                print(f"  infer {n:4d}  {policy.last_inference_ms:5.0f} ms  "
                      f"grip {' '.join('C' if v > 0 else 'o' for v in g)}")
                if preview is not None:
                    decision = gate(preview, obs, policy, conf, step, episode, keys)
                    if decision == "end":
                        print("\n[preview] rollout ended before this chunk; the arm holds its last target")
                        ended = "reset by user"
                        break
                    t0 = time.perf_counter()     # the wait must not count against this tick

            if args.dry_run:
                print(f"    step {step:4d}  {action.step_m * 1000:5.1f} mm  "
                      f"{np.degrees(action.step_rad):4.1f} deg  grip {action.gripper:.0f}"
                      + (f"  limited: {','.join(action.limited)}" if action.limited else ""))
            else:
                # From the last COMMANDED target, not the measured pose: the
                # arm lags its target under impedance control, and restarting
                # from where it is would step the target backwards.
                start_T = last_T if last_T is not None else policy.tcp_T(obs)
                if action.gripper != prev_gripper:
                    robot.set_gripper(action.gripper)
                    prev_gripper = action.gripper
                servo_toward(
                    robot, start_T, action.tcp_position, action.tcp_quat_xyzw, n_sub, t0, period,
                    sent=None if cmd_log is None else (
                        lambda pos, quat, reply: cmd_log.command(
                            pos, quat, step, action.tcp_position, action.tcp_quat_xyzw,
                            action.gripper, action.limited, reply)))
                last_T = pp.pose_to_T(action.tcp_position, action.tcp_quat_xyzw)
                if action.limited:
                    print(f"    step {step:4d} limited: {','.join(action.limited)}")

            step += 1
            wait = t0 + period - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
    except KeyboardInterrupt:
        print("\nStopped by user.")
        ended = "stopped by user"
    except BaseException as e:
        ended = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        if preview is not None:
            preview.set_status(f"rollout {episode} over ({ended}); r in the terminal starts the next")
        commands = cmd_log.stop() if cmd_log is not None else None
        if commands and "pos_err_mm" in commands:
            e, r = commands["pos_err_mm"], commands["rot_err_deg"]
            print(f"commanded vs measured ({commands['rows']} rows): "
                  f"pos err mean {e['mean']:.1f}  p95 {e['p95']:.1f}  max {e['max']:.1f} mm; "
                  f"rot err mean {r['mean']:.2f}  max {r['max']:.2f} deg  -> {cmd_log.path}")
        if recorder is not None:
            d = recorder.stop(ended, {"ticks": step, "inferences": policy.n_inferences - n_start,
                                      "commands": commands})
            print(f"video: {d}  ({recorder.n_frames} frames, {recorder.n_frames / recorder.fps:.1f} s"
                  + (f", {recorder.late} late" if recorder.late else "")
                  + (f", ERROR {recorder.error}" if recorder.error else "") + ")")

    if reach_waits:
        print(f"wait-reach ({args.wait_reach}): {reach_waits} waits, {reach_wait_s:.1f} s in total "
              f"(mean {1e3 * reach_wait_s / reach_waits:.0f} ms), {reach_timeouts} timed out")
    print(f"\nRan {step} ticks, {policy.n_inferences - n_start} inferences ({ended}). Output: {out}")
    return ended, label_path


def gate(preview, obs, policy: SpherePolicy, conf, step, episode, keys=None) -> str:
    """Publish this inference to the --obs-preview page and wait: "proceed" or "end"."""
    from deploy.sphere import obs_preview

    payload = obs_preview.build_payload(policy.last_request, policy, conf, obs, step, episode,
                                        preview.render, plan_images(obs, policy, conf))
    preview.publish(payload)
    if not preview.auto:
        print(f"    [preview] waiting for Proceed / Space at {preview.url}  (r ends the rollout)")
    return preview.wait(None if keys is None else keys.poll)


def start_preview(args, policy: SpherePolicy):
    """--obs-preview's server, with the sphere renderer for this checkpoint."""
    from deploy.sphere import obs_preview

    try:
        preview = obs_preview.ObsPreview(args.obs_preview_host, args.obs_preview_port)
    except OSError as e:
        raise SystemExit(f"--obs-preview: cannot serve on {args.obs_preview_host}:{args.obs_preview_port} ({e}); "
                         f"pass another --obs-preview-port")
    nside = int(policy.server_metadata.get("hp_nside") or 32)
    preview.render = obs_preview.SphereRender(nside, wrist_K=policy.wrist_prep.K)
    preview.set_status("ready: press r in the terminal to start a rollout")
    print(f"obs preview: {preview.url}  (every chunk waits for Proceed / Space there)")
    return preview


def session(robot, keys, rollout, ask=None, save=None):
    """ready -> r -> rollout -> label -> home -> ready ..., until q or Ctrl+C.

    rollout(episode) runs one and returns (how it ended, its label's JSON file).
    Returns the number of rollouts run.
    """
    from deploy import rollout_prompt

    ask = ask or rollout_prompt.ask_label
    save = save or rollout_prompt.save_review
    episode = 0
    try:
        while True:
            keys.flush()        # an r typed during the home or the label must not start the arm
            print(f"\nREADY. Press r to start rollout {episode + 1} (r again ends it), q to quit.")
            if keys.wait("rq") != "r":
                break
            episode += 1
            ended, label_path = rollout(episode)
            if ended == "stopped by user":      # Ctrl+C: out, without moving the arm again
                break
            name = os.path.basename(os.path.dirname(label_path))
            outcome, notes = ask(name, ended, keys)
            save(label_path, outcome, notes)
            print(f"label: {outcome or 'none'}" + (f"  ({notes})" if notes else "") + f"  -> {label_path}")
            print("Homing...")
            robot.home()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    return episode


def main():
    args = parse_args()
    conf = load_conf(args.config)
    if needs_sensor_depth(conf):             # before anything connects or moves
        raise SystemExit(SENSOR_DEPTH_UNSUPPORTED)
    try:
        resolve_dropped(conf, args.drop_cameras)
    except ValueError as e:
        raise SystemExit(f"--drop-cameras: {e}")
    rate = float(args.rate or conf.get("rate_hz", 7.5))
    servo_hz = float(args.servo_hz or conf.get("servo_hz", 50.0))
    n_sub = max(1, int(round(servo_hz / rate)))

    robot = RobotClient(args.url)
    ctrl = robot.ctrl_space
    if ctrl is not None and ctrl != "cartesian":
        raise SystemExit(
            f"the robot server is in '{ctrl}' space; the sphere policy commands "
            f"TCP poses. Restart it:\n" + RESTART)

    # The home runs while the depth model loads and warms up (~7 s with FFS),
    # so it starts before the camera and policy-server checks below have passed.
    finish_home = None
    if args.home and not args.dry_run and not args.check_geometry:
        print("Homing...")
        finish_home = start_home(args.url)
    try:
        get_obs = make_get_obs(robot, conf)
    finally:
        if finish_home is not None:
            finish_home()
    robot_mask, mask_note = None, ""
    if conf.get("robot_mask"):
        if args.mask_robot:
            raise SystemExit("--mask-robot: this config already masks the robot the way its checkpoint trained "
                             "(robot_mask block); drop the flag")
        if args.no_mask_robot:
            print("robot mask OFF (--no-mask-robot)  (NOT a trained condition: this checkpoint trained on masked depth)")
        else:
            from deploy.sphere.robot_mask import from_conf

            robot_mask, mask_note = from_conf(conf, REPO), "  (as trained)"
    elif args.no_mask_robot:
        raise SystemExit("--no-mask-robot: this config has no robot_mask block, nothing to turn off")
    elif args.mask_robot:
        from deploy.sphere.robot_mask import RobotDepthMask

        robot_mask = RobotDepthMask(conf, REPO, args.mask_robot_margin_mm / 1000.0, args.mask_robot_keep_fingers)
        mask_note = "  (NOT a trained condition: the training clouds contain the arm)"
    if robot_mask is not None:
        raw_get_obs, get_obs = get_obs, robot_mask.wrap(get_obs)
    obs = get_obs()
    if robot_mask is not None:
        print(robot_mask.describe() + mask_note)
    if obs.ee_position is None or not np.all(np.isfinite(obs.ee_position)):
        raise SystemExit(f"no valid TCP pose from the robot: {obs.ee_position}")
    check_cameras(obs, conf)

    connect = not args.check_geometry
    policy = SpherePolicy(conf, REPO, table_z=0.0,
                          host=args.policy_host, port=args.policy_port,
                          exec_steps=args.exec_steps, speed_scale=args.speed_scale,
                          max_step_m=args.max_step_m, max_step_rad=args.max_step_rad,
                          jpeg=not args.no_jpeg, connect=connect, drop_cameras=args.drop_cameras,
                          instruction=args.instruction)
    table_z = resolve_table_z(args, conf, obs, policy)
    policy.set_table_z(table_z)
    print(f"table_z = {table_z:+.4f} m (W = base shifted down by this)")
    out = out_dir(args)

    if args.check_geometry:
        print("Geometry check (no motion):")
        check_geometry(obs, policy, conf, out)
        if robot_mask is not None:
            write_robot_mask_views(raw_get_obs(), robot_mask, out)
        return

    save_run_info(os.path.join(out, "run.json"), args, policy, table_z,
                  robot_mask=None if robot_mask is None else robot_mask.describe() + mask_note)
    print(describe_drop(conf, policy.dropped))
    print(f"policy server: {policy.server_metadata}")
    print(f"calibration {policy.calib_path} ({policy.calib_hash})")
    print(f"rate {rate:g} Hz, {n_sub} servo sub-steps/tick, exec {policy.exec_steps} steps/chunk, "
          f"speed {policy.speed_scale:g}x, caps {policy.max_step_m * 1000:.0f} mm / "
          f"{np.degrees(policy.max_step_rad):.1f} deg per tick"
          + ("  [DRY RUN]" if args.dry_run else ""))
    if policy.instruction:
        print(f"instruction (this run, --instruction): {policy.instruction!r}")
    elif policy.server_metadata.get("instruction"):
        src = "the server's config / --instruction" if policy.server_metadata.get("instruction_source") == "config" \
            else "fixed, from the checkpoint"
        print(f"instruction ({src}): {policy.server_metadata['instruction']!r}")
    trained_hz = float(conf.get("rate_hz", 7.5))
    if abs(rate - trained_hz) > 1e-6:
        print(f"NOTE: {rate:g} Hz is not this policy's {trained_hz:g} Hz training tick: one step per tick, "
              f"so it plays at {rate / trained_hz:.2f}x speed.")

    from deploy.rollout_prompt import KeyReader

    preview = start_preview(args, policy) if args.obs_preview else None

    def rollout(episode, keys=None):
        return run_rollout(args, conf, robot, policy, get_obs, out, table_z, rate, n_sub, keys, episode,
                           preview=preview)

    with KeyReader() as keys:
        if args.dry_run or args.no_wait or not keys.enabled:
            if not (args.dry_run or args.no_wait):
                print("stdin is not a terminal, so there are no keys to wait for: running one rollout now")
            rollout(1)
        else:
            session(robot, keys, lambda episode: rollout(episode, keys))


def start_video(args, conf, policy, out, table_z, rate):
    """The rollout's video recorder, already sampling; None when this run is not recorded."""
    if args.no_video or (args.dry_run and not args.video):
        return None
    from deploy import rollout_video as rv

    ckpt = policy.server_metadata.get("checkpoint") or conf.get("checkpoint") or "rollout"
    title = rv.sanitize(args.title) if args.title else rv.checkpoint_title(ckpt)
    # One folder per task (the config's `task`), so the rollouts folder stays browsable.
    root = os.path.join(args.video_dir, rv.sanitize(conf["task"])) if conf.get("task") else args.video_dir
    d = rv.next_rollout_dir(root, title)
    cams = [c["name"] for c in conf["side_cameras"]] + [conf["wrist_camera"]["name"]]
    info = {"title": title, "checkpoint": ckpt, "config": os.path.abspath(args.config),
            "task": conf.get("task"), "dry_run": bool(args.dry_run), "rate_hz": rate,
            "exec_steps": policy.exec_steps, "speed_scale": policy.speed_scale,
            "dropped_cameras": list(policy.dropped), "table_z": table_z, "run_out": out,
            "server": policy.server_metadata, "args": vars(args),
            "robot_mask": None if args.no_mask_robot else conf.get("robot_mask")}
    rec = rv.RolloutRecorder(args.url, cams, d, fps=args.video_fps, info=info).start()
    print(f"recording video: {d}")
    return rec


if __name__ == "__main__":
    main()
