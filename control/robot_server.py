#!/usr/bin/env python3
"""Pure robot/camera HTTP server — no diffusion-policy dependency.

Endpoints:

  POST /get_obs      -> full observation (camera RGB/D + robot state). Several
                        MB per call; use /get_state in a control loop.
  POST /get_state    -> proprioception only (pose, joints, gripper, FT wrench)
  POST /servo        -> set one target pose, non-blocking. For control loops.
  POST /servo_joint  -> set one joint target, non-blocking (a joint --controller)
  POST /goto         -> interpolated/blocking move. For scripted setup moves.
  POST /set_gripper  -> open/close the gripper
  POST /pause        -> hold: motion commands are accepted but not applied
  POST /resume       -> apply motion commands again
  POST /home         -> home the robot and restore the impedance controller
  GET  /panel        -> live HTML panel (camera feeds, EE pose, gripper, reset)
  GET  /camera/<cam>.jpg -> latest JPEG frame from a camera by name
  GET  /frames       -> one frameset per camera (RGB, IR pair where streamed, device
                        timestamp and frame number) as an uncompressed .npz, for
                        record/robot_recorder.py. ?cams= ?ir= ?wait_cam=&after=&timeout=
  POST /cameras/info -> per-camera configuration + factory calibration
  GET  /stereo       -> IR left/right + RGB + stereo calibration of every camera
                        configured with `ir: true` (realsense backend), as one
                        uncompressed .npz. ?cams=a,b to pick. For live stereo
                        depth (scripts/live_ffs_pcd.py --server) without
                        fighting the server for the USB devices.
  GET  /overlay      -> where the gripper projects to in each calibrated camera
  POST /takeover     -> hand the arm to the spacemouse (a policy may keep running)
  POST /cameras/stop -> stop the realsense nodes, freeing the USB devices
  POST /cameras/start-> relaunch them
  GET  /cameras/status
  GET  /health

Payloads use base64-encoded numpy arrays (matches the convention of the other
crisp_py Flask servers like pink_ik_server.py).

Example:
  python -m control.robot_server --cameras cam1,cam4 --port 7000
"""

import argparse
import os
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from flask import Flask, Response, jsonify, request
from scipy.spatial.transform import Rotation as R, Slerp

from control.home_pose import (HomePoseError, load_home_config,
                               load_task_feedforward_force,
                               load_task_home, load_task_setting,
                               load_time_to_home, task_file,
                               validate_feedforward_force)
from control.controllers import ControllerError, load_controller
from control.integral_offset import IntegralOffset, parse_settings
from control.robot_io import as_vector, encode_array
from crisp_py.gripper.gripper import Gripper, GripperConfig
from crisp_py.robot import Pose, Robot
from crisp_py.robot_config import FrankaConfig



def load_robot_config(task: str | None = None) -> FrankaConfig:
    """FrankaConfig with the home pose from config/home_pose.yaml.

    With ``task``, the home pose (and time_to_home, if set there) comes from
    config/tasks/<task>.yaml instead. A missing or broken task file raises:
    homing to some other pose than the one asked for is not a safe fallback.
    """
    config = FrankaConfig()
    if task is None:
        config.home_config = load_home_config()
        config.time_to_home = load_time_to_home(config.time_to_home)
        source = "config/home_pose.yaml"
    else:
        config.home_config = load_task_home(task)
        config.time_to_home = load_time_to_home(
            load_time_to_home(config.time_to_home), path=task_file(task))
        source = f"task '{task}', config/tasks/{task}.yaml"
    pretty = ", ".join(f"{v:+.4f}" for v in config.home_config)
    print(f"Home pose: [{pretty}]  ({source})")
    return config


# ---------------------------------------------------------------------------
# RobotServer — wraps Robot + Gripper + CameraHub and exposes the API.
# ---------------------------------------------------------------------------
class RobotServer:

    def __init__(self,
                 cameras: list[str] | None = None,
                 controller: str | None = None,
                 ft_sensor: bool = False,
                 do_home: bool = False,
                 gripper_stroke_mm: float = 85.0,
                 inhand_camera: str | None = None,
                 camera_backend: str = "realsense",
                 camera_serials: dict | None = None,
                 takeover_speed: float = 1.0,
                 task: str | None = None,
                 ff_force_z: float | None = None,
                 integral: bool = False):
        # Which entry of config/controllers.yaml this server runs (None = its
        # default). The control space comes with the controller.
        self.controller = load_controller(controller)
        self.ctrl_space = ctrl_space = self.controller.space
        # Which config/tasks/<task>.yaml supplied the home pose; None = default.
        self.task = task
        # Constant feedforward force [N, base frame] the Cartesian controller
        # adds to the impedance law, to cancel payload weight the Franka does
        # not know about. From the task file; ff_force_z overrides its z.
        force = (load_task_feedforward_force(task) if task is not None
                 else [0.0, 0.0, 0.0])
        if ff_force_z is not None:
            force[2] = float(ff_force_z)
        self.ff_force = validate_feedforward_force(force)
        # Software integral term (control/integral_offset.py): shifts the pose
        # SENT to the controller until the measured pose sits on the commanded
        # one. Off unless the task file has an `integral:` block or
        # integral is set. None = off, and then nothing below changes.
        settings = parse_settings(
            load_task_setting(task, "integral") if task is not None else None,
            enable=integral)
        if settings is not None and ctrl_space != "cartesian":
            print("Integral term ignored: it needs a cartesian --controller")
            settings = None
        self.integral = IntegralOffset(**settings) if settings else None
        # The pose the client last asked for, and the object crisp_py holds
        # for what was actually sent (= commanded + offset). Both guarded by
        # _cmd_lock: servo() runs on Flask threads, the integrator on its own.
        self._cmd_pose = None
        self._sent_pose = None
        self._cmd_lock = threading.Lock()
        self._integral_stop = threading.Event()
        self._integral_thread = None
        # Nominal full-open stroke, used only to turn the normalised 0..1
        # gripper value into a millimetre reading for the panel. Robotiq 2F-85
        # is 85 mm. This is derived, not measured.
        self.gripper_stroke_mm = gripper_stroke_mm
        self.inhand_camera = inhand_camera
        # Paused = motion commands are accepted but not applied, so the arm
        # holds its last target while a running policy keeps looping. Refusing
        # them instead would crash the caller mid-rollout.
        self.paused = False
        self.paused_at = None
        # Takeover: a human jogging with the spacemouse while a policy keeps
        # running. Distinct from paused -- paused means nobody is driving,
        # takeover means somebody else is -- and both block a policy's
        # commands, so the two are reported separately.
        self.takeover = None
        self.takeover_speed = float(takeover_speed)

        # Gripper
        print("Initializing gripper...")
        gripper_cfg = GripperConfig.from_yaml("./config/gripper_robotiq.yaml")
        self.gripper = Gripper(gripper_config=gripper_cfg)
        self.gripper.wait_until_ready()
        self.gripper.set_target(1.0)

        # Robot
        print("Initializing robot...")
        self.robot = Robot(namespace="", robot_config=load_robot_config(task))
        self.robot.wait_until_ready()

        # Cameras are set up BEFORE any motion: a camera problem must not
        # be discovered after the arm has already homed.
        # Cameras: one independent subscription set per camera, no
        # cross-camera synchroniser, so a subset launch works fine.
        # Observations come from the shared Observer, so the server is one
        # consumer of it rather than a parallel implementation. Swapping
        # camera backends is the same one argument here as anywhere else.
        from control.observer import Observer
        self.observer = Observer(
            backend=camera_backend,
            cameras=cameras,
            serials=camera_serials,
            inhand_camera=inhand_camera,
            ft_sensor=ft_sensor,
            robot=self.robot, gripper=self.gripper,
        )
        # Resolve now that the Observer has read config/cameras.yaml.
        self.inhand_camera = self.inhand_camera or self.observer.inhand_camera
        self.cameras = self.observer.cameras      # panel + JPEG endpoints

        self.joint_state_sub = self.observer.proprio

        # Where the gripper is in each camera's picture. Panel decoration, but
        # also the standing check on the calibrations: the gripper is visible
        # in the feeds, so a cross that sits anywhere else is a calibration
        # that has drifted. Cameras without a calibration entry are simply
        # absent from the overlay.
        self._projectors = {}
        self._frame_sizes = {}
        try:
            from control.projection import Chain, ToolProjector
            chain = Chain.from_urdf()
            for name in self.observer.camera_names:
                projector = ToolProjector.for_camera(name, chain=chain)
                if projector is not None:
                    self._projectors[name] = projector
            if self._projectors:
                print(f"Tool overlay: {', '.join(sorted(self._projectors))}")
        except Exception as e:
            # A missing URDF or a malformed calibration must not stop the
            # server from driving the robot.
            print(f"Tool overlay unavailable: {e}")

        if do_home:
            print("Going to home position — THE ARM WILL MOVE...")
            self.robot.home()
        else:
            print("Skipping home (pass --home to move the arm to its home pose)")

        self._switch_to_impedance_controller()


        print("Waiting for joint/gripper streams...")
        self.observer.wait_until_ready(timeout=20.0, require_cameras=False)
        if self.cameras.camera_names:
            if self.cameras.wait_for_any(timeout=15.0):
                print(f"Cameras streaming: {', '.join(self.cameras.ready_cameras())}")
            else:
                print("WARNING: no camera frames yet; /get_obs will report them missing")

        # Tunable interpolation count for goto()
        self.n_interpolation = 10
        self._goto_lock = threading.Lock()
        if self.integral is not None:
            self._integral_thread = threading.Thread(
                target=self._integral_loop, name="integral-offset", daemon=True)
            self._integral_thread.start()
        print("RobotServer ready.")

    def _switch_to_impedance_controller(self):
        """Activate self.controller: its space's ros2_control controller,
        with its parameter file."""
        config = self.controller.file
        print(f"Controller: {self.controller.name} ({self.ctrl_space})  {config}")
        # The parameters as loaded, for /robot/config: the file can be edited
        # while the server runs, and a recording must store what was in force.
        try:
            self.impedance_loaded = {"file": config, "text": self.controller.path.read_text()}
        except OSError as e:
            self.impedance_loaded = {"file": config, "text": None, "error": str(e)}
        if self.ctrl_space == "joint":
            self.robot.controller_switcher_client.switch_controller(
                "joint_impedance_controller")
            self.robot.joint_controller_parameters_client.load_param_config(
                file_path=self.controller.path)
        else:
            self.robot.controller_switcher_client.switch_controller(
                "cartesian_impedance_controller")
            self.robot.cartesian_controller_parameters_client.load_param_config(
                file_path=self.controller.path)
            # Set here because this runs at start-up and after every home();
            # crisp_py then republishes it at its own rate. Left unset when
            # zero, so the default behaviour publishes nothing at all.
            if any(self.ff_force):
                self.robot.set_target_wrench(force=self.ff_force)
                print(f"Feedforward force: {self.ff_force} N (base frame)")
            self._set_integral_stiffness()

    # -- integral term ---------------------------------------------------
    def _set_integral_stiffness(self):
        """Size the offset clamp from the stiffness just loaded: the cap is in
        newtons, so the offset allowed is max_force / k_pos."""
        integral = getattr(self, "integral", None)
        if integral is None:
            return
        try:
            params = yaml.safe_load(self.impedance_loaded.get("text") or "") or {}
            k = [float(params[f"task.k_pos_{axis}"]) for axis in "xyz"]
        except Exception as e:
            # Unknown stiffness: assume a stiff controller, which gives the
            # smallest offset, so the force cap still holds.
            k = [1500.0] * 3
            print(f"Integral term: could not read k_pos ({e}); assuming {k[0]:g} N/m")
        integral.set_stiffness(k)
        s = integral.status()
        print(f"Integral term: axes {s['axes']}, gain {s['gain']:g}/s, at most "
              f"{s['max_force']:g} N = {s['max_offset_mm']} mm of offset")

    def tune_status(self) -> dict:
        return {"ok": True,
                "feedforward_force": list(self.ff_force),
                "integral": None if self.integral is None else self.integral.status()}

    def tune(self, changes: dict) -> dict:
        """Change the integral settings and the feedforward force on the
        running server (POST /tune). Everything is validated before anything
        is applied. Not saved: a restart goes back to the task file/flags.

        Keys: gain, max_force, settle_s, max_speed, max_error, axes (integral
        term), reset (true: zero the integral offset), feedforward_force
        [fx, fy, fz] or ff_force_z (newtons).
        """
        if not isinstance(changes, dict):
            raise ValueError("expected a JSON object of settings")
        changes = dict(changes)
        reset = bool(changes.pop("reset", False))
        force = None
        if "feedforward_force" in changes:
            force = validate_feedforward_force(changes.pop("feedforward_force"))
        if "ff_force_z" in changes:
            z = changes.pop("ff_force_z")
            force = list(self.ff_force) if force is None else force
            force = validate_feedforward_force([force[0], force[1], z], "ff_force_z")
        if force is not None and self.ctrl_space != "cartesian":
            raise ValueError("the feedforward force needs a cartesian --controller")
        if (changes or reset) and self.integral is None:
            raise ValueError("the integral term is off; start the server with "
                             "--integral or an `integral:` block in the task file")

        if changes or reset:
            with self._cmd_lock:
                before = self.integral.offset
                self.integral.configure(**changes)      # raises before applying
                if reset:
                    self.integral.reset()
                cmd = self._cmd_pose
                if (cmd is not None and self.robot._target_pose is self._sent_pose
                        and not np.array_equal(self.integral.offset, before)):
                    self._publish_cmd(cmd)
            print(f"Tuned integral term: {self.integral.settings()}"
                  + ("  (offset reset)" if reset else ""))
        if force is not None:
            self.ff_force = force
            # Zeros are sent too: crisp_py keeps republishing the last wrench.
            self.robot.set_target_wrench(force=force)
            print(f"Tuned feedforward force: {force} N")
        return self.tune_status()

    def _publish_cmd(self, cmd: Pose):
        """Send cmd + offset to the controller. Caller holds _cmd_lock."""
        self.robot.set_target(pose=Pose(
            position=cmd.position + self.integral.offset,
            orientation=cmd.orientation))
        # set_target stores a copy; keep that object so the integrator can
        # tell whether the target in force is still the one sent from here.
        self._sent_pose = self.robot._target_pose

    def _send_pose(self, position, orientation):
        """Every pose target goes through here. Without the integral term it
        is a plain set_target, exactly as before."""
        cmd = Pose(position=np.asarray(position, dtype=np.float64),
                   orientation=orientation)
        if self.integral is None:
            self.robot.set_target(pose=cmd)
            return
        with self._cmd_lock:
            self._cmd_pose = cmd
            self._publish_cmd(cmd)

    def _integral_loop(self, period: float = 0.02):
        """Advance the integrator at 50 Hz and re-send the target when the
        offset changes, so the correction applies even when no client is
        sending (between chunks, or after a teleop exits)."""
        last = time.perf_counter()
        warned = False
        while not self._integral_stop.wait(period):
            now = time.perf_counter()
            dt, last = min(now - last, 0.1), now
            try:
                takeover = self.takeover is not None and self.takeover.active
                with self._cmd_lock:
                    cmd = self._cmd_pose
                    # The target in force is no longer the one sent from here
                    # (home, takeover, ...): the stored command is stale, and
                    # re-sending it would pull the arm back to an old pose.
                    if cmd is not None and self.robot._target_pose is not self._sent_pose:
                        self._cmd_pose = cmd = None
                    if (cmd is None or self.paused or takeover
                            or self._goto_lock.locked()):
                        self.integral.hold()
                        continue
                    before = self.integral.offset
                    offset = self.integral.update(
                        cmd.position, self.robot.end_effector_pose.position, dt)
                    if not np.array_equal(offset, before):
                        self._publish_cmd(cmd)
            except Exception as e:
                if not warned:
                    print(f"Integral term: {type(e).__name__}: {e}")
                    warned = True

    # -- state (cheap) ---------------------------------------------------
    def get_state(self) -> dict:
        """Robot proprioception only — no camera frames.

        /get_obs base64-encodes 3 RGB + 3 depth + in-hand RGB/D on every call,
        which is a few MB per request. A control loop that only needs the pose
        should poll this instead.
        """
        state = self.observer.get_state()
        ee = self.robot.end_effector_pose
        gripper_value = state.gripper_value
        return {
            "timestamp": time.time(),
            "paused": self.paused,
            "ee_position": encode_array(np.asarray(ee.position, dtype=np.float32)),
            "ee_quat_xyzw": encode_array(ee.orientation.as_quat().astype(np.float32)),
            "joint_values": encode_array(
                np.asarray(self.robot.joint_values, dtype=np.float32)),
            "gripper_value": gripper_value,
            # gripper_value is the raw Robotiq reading, 1 = closed, so the
            # opening is the remainder of the stroke (0 mm when fully closed).
            "gripper_width_mm": (None if gripper_value is None
                                 else float(np.clip(1.0 - gripper_value, 0.0, 1.0))
                                 * self.gripper_stroke_mm),
            "gripper_state": encode_array(state.gripper_state),
            "ft_wrench": encode_array(state.ft_wrench),
            # Metres, base frame: what the integral term is adding to the
            # commanded position. None when the term is off.
            "integral_offset": (None if self.integral is None
                                else [float(v) for v in self.integral.offset]),
        }

    # -- observation -----------------------------------------------------
    def get_obs(self, include_depth: bool = True) -> dict:
        """Return the latest observation as a JSON-serialisable dict."""
        # Whatever each camera has right now. No blocking wait: a camera that
        # is down reports null instead of wedging the request forever.
        # Uses only the accessors BOTH camera backends share -- rgb(), depth(),
        # status(). CameraHub also has frame(), RealsenseCameras does not, and
        # depending on it silently bound this endpoint to the ROS backend.
        status = self.cameras.status()
        camera_payload = {}
        for name in self.cameras.camera_names:
            info = status.get(name, {})
            stale = bool(info.get("stale", True))
            # A stale frame is sent as null: a camera that fell off the USB bus
            # leaves its last image in memory forever, and handing that to a
            # policy is worse than handing it nothing.
            camera_payload[name] = {
                "rgb": encode_array(None if stale else self.cameras.rgb(name)),
                "depth": encode_array(None if (stale or not include_depth)
                                      else self.cameras.depth(name)),
                "age_s": info.get("age_s"),
                "stale": stale,
            }

        # Proprioception comes from get_state() rather than being rebuilt here,
        # so the two endpoints cannot drift apart.
        payload = self.get_state()
        payload.update({
            "cameras": camera_payload,
            "camera_names": list(self.cameras.camera_names),
            "inhand_camera": self.inhand_camera,
        })
        return payload

    # -- takeover --------------------------------------------------------
    def set_takeover(self, on: bool) -> dict:
        """Hand the arm to the spacemouse, or hand it back.

        Taking over does not stop the policy: its commands keep arriving and
        keep being dropped, so it goes on planning against the arm the human
        is moving. Handing back is just letting those commands through again --
        pi0.5 applies its joint deltas to the *measured* position, so it picks
        up from wherever the arm now is with no jump and no reset.
        """
        if on:
            if self.takeover is None:
                from control.takeover import SpacemouseTakeover
                self.takeover = SpacemouseTakeover(
                    robot=self.robot, gripper=self.gripper,
                    control_space=self.ctrl_space,
                    speed=self.takeover_speed)
            status = self.takeover.start()
            if status.get("error"):
                print(f"Takeover refused: {status['error']}")
            else:
                print("Takeover: the spacemouse has the arm; "
                      "policy commands are being dropped")
            return status

        if self.takeover is None:
            return {"active": False, "error": None}
        status = self.takeover.stop()
        print("Takeover released; policy commands apply again")
        return status

    def takeover_status(self) -> dict:
        """Never raises. /health reports this, and RobotClient calls /health
        before anything else -- so an optional extra that throws here would
        stop every client from connecting at all, which is a far worse failure
        than the feature being unavailable."""
        takeover = getattr(self, "takeover", None)
        if takeover is None:
            return {"active": False, "error": None}
        try:
            return takeover.status()
        except Exception as e:
            return {"active": False, "error": f"{type(e).__name__}: {e}"}

    # -- overlay ---------------------------------------------------------
    def _frame_size(self, name):
        """(width, height) of a camera's frames, read once and remembered."""
        if name not in self._frame_sizes:
            rgb = self.cameras.rgb(name)
            if rgb is None:
                return None
            self._frame_sizes[name] = (rgb.shape[1], rgb.shape[0])
        return self._frame_sizes[name]

    def tool_overlay(self, frame: str = "fingertip") -> dict:
        """Where the gripper projects to in each calibrated camera, right now.

        Kept off /get_state deliberately: that is the control loop's hot path
        at 50 Hz and it does not need forward kinematics run for it.
        """
        joints = self.robot.joint_values
        if joints is None or len(joints) < 7:
            return {"ok": False, "error": "no joint values"}

        cameras = {}
        for name, projector in self._projectors.items():
            size = self._frame_size(name)
            if size is None:
                continue
            try:
                cameras[name] = projector.project(joints, size, frame=frame)
            except Exception as e:
                cameras[name] = {"error": str(e)}

        out = {"ok": True, "frame": frame, "cameras": cameras}
        # FK against the pose the driver reports: if these disagree the
        # overlay is drawing the wrong thing, and the panel should say so
        # rather than showing a confident cross.
        try:
            from control.projection import Chain, fk_residual
            ee = self.robot.end_effector_pose
            chain = next(iter(self._projectors.values())).chain \
                if self._projectors else Chain.from_urdf()
            pos_err, rot_err = fk_residual(
                chain, np.asarray(joints)[:7], ee.position,
                ee.orientation.as_quat())
            out["fk_residual_mm"] = round(pos_err * 1000.0, 2)
            out["fk_residual_deg"] = round(rot_err, 3)
        except Exception:
            pass
        return out

    # -- panel -----------------------------------------------------------
    @property
    def camera_names(self) -> list[str]:
        return list(self.cameras.camera_names)

    def camera_jpeg(self, cam_name: str, quality: int = 70) -> bytes | None:
        """Latest frame from one camera as JPEG, or None if it has none yet.

        Non-blocking by construction: CameraHub just hands back whatever it
        last received, so a camera that is down costs a 503 rather than
        wedging a Flask worker.
        """
        import cv2

        # max_age=inf: the panel wants to show the last frame with a STALE
        # badge rather than a blank tile. Only the UI may do this.
        rgb = self.cameras.rgb(cam_name, max_age=float("inf"))
        if rgb is None:
            return None
        bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr,
                               [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok else None

    def stereo_npz(self, names: list[str] | None = None) -> tuple[bytes, list[str]]:
        """IR pair + RGB + calibration per camera, packed as an .npz.

        Keys per camera <c>: <c>/ir_left, <c>/ir_right, <c>/rgb (one frameset),
        <c>/stamp, <c>/calibration (camera_info.yaml key), and the factory
        stereo calibration <c>/K_ir, baseline, K_col, dist_col, col_size,
        R_ir2col, t_ir2col. Stale cameras are left out; `cameras` lists the rest.
        """
        import io

        names = names or self.cameras.stereo_cameras()
        out, served = {}, []
        for n in names:
            snap = self.cameras.stereo(n)
            if snap is None:
                continue
            served.append(n)
            for k in ("ir_left", "ir_right", "rgb"):
                out[f"{n}/{k}"] = np.asarray(snap[k])
            out[f"{n}/stamp"] = np.float64(snap["stamp"])
            out[f"{n}/calibration"] = np.array(snap["calibration"])
            for k, v in snap["calib"].items():
                out[f"{n}/{k}"] = np.asarray(v)
        out["cameras"] = np.array(served)
        buf = io.BytesIO()
        np.savez(buf, **out)
        return buf.getvalue(), served

    def frames_npz(self, names: list[str] | None = None, ir: list[str] | None = None,
                   wait_cam: str | None = None, after: int | None = None,
                   timeout: float = 0.0) -> tuple[bytes, list[str]]:
        """One frameset per camera for a recorder, packed as an .npz.

        Keys per camera <c>: <c>/rgb, <c>/stamp (host arrival time), <c>/ts_ms
        (device timestamp), <c>/frame_no, and <c>/ir_left + <c>/ir_right for the
        cameras in `ir` (default: every camera streaming IR) -- colour and IR
        are from the same frameset. Stale cameras are left out; `cameras`
        lists the rest.

        wait_cam/after: block (at most `timeout` s) until that camera's frame
        number is no longer `after`, so a recorder polling in a loop gets
        exactly one bundle per frame of its clock camera.
        """
        import io

        names = names or list(self.cameras.camera_names)
        if wait_cam is not None and after is not None:
            deadline = time.time() + max(0.0, timeout)
            while self.cameras.frame_no(wait_cam) == after and time.time() < deadline:
                time.sleep(0.002)
        out, served = {}, []
        for n in names:
            snap = self.cameras.frameset(n, ir=(ir is None or n in ir))
            if snap is None:
                continue
            served.append(n)
            out[f"{n}/rgb"] = np.asarray(snap["rgb"])
            if snap["ir_left"] is not None:
                out[f"{n}/ir_left"] = np.asarray(snap["ir_left"])
                out[f"{n}/ir_right"] = np.asarray(snap["ir_right"])
            out[f"{n}/stamp"] = np.float64(snap["stamp"])
            out[f"{n}/ts_ms"] = np.float64(np.nan if snap["ts_ms"] is None else snap["ts_ms"])
            out[f"{n}/frame_no"] = np.int64(-1 if snap["frame_no"] is None else snap["frame_no"])
        out["cameras"] = np.array(served)
        buf = io.BytesIO()
        np.savez(buf, **out)
        return buf.getvalue(), served

    def robot_config(self) -> dict:
        """The robot-side settings a recording should carry: control space,
        impedance profile and its parameters as loaded, home pose, gripper."""
        import yaml

        def plain(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            if isinstance(v, (list, tuple)):
                return [plain(x) for x in v]
            if isinstance(v, dict):
                return {str(k): plain(x) for k, x in v.items()}
            return v if isinstance(v, (str, int, float, bool, type(None))) else repr(v)

        cfg = getattr(self.robot, "config", None)
        loaded = dict(getattr(self, "impedance_loaded", None) or {})
        try:
            loaded["parameters"] = plain(yaml.safe_load(loaded["text"])) if loaded.get("text") else None
        except yaml.YAMLError:
            loaded["parameters"] = None
        task = self.task
        return {"ok": True, "control_space": self.ctrl_space,
                "controller": self.controller.name,
                # Legacy key, read by the recorder: now the controller name.
                "compliance": self.controller.name,
                "impedance": loaded, "task": task,
                "feedforward_force": list(self.ff_force),
                "integral": None if self.integral is None else self.integral.status(),
                "home_pose_source": (f"config/tasks/{task}.yaml" if task else "config/home_pose.yaml"),
                "home_config": plain(getattr(cfg, "home_config", None)),
                "time_to_home": plain(getattr(cfg, "time_to_home", None)),
                "robot_config": plain({k: v for k, v in vars(cfg).items() if not k.startswith("_")}
                                      if cfg is not None and hasattr(cfg, "__dict__") else {}),
                "gripper_stroke_mm": self.gripper_stroke_mm,
                "gripper_config": "config/gripper_robotiq.yaml",
                "n_interpolation": getattr(self, "n_interpolation", None),
                "takeover_speed": self.takeover_speed}

    def cameras_info(self) -> dict:
        """How each camera is configured, its factory calibration, and which
        cameras config file the server was started with."""
        info = self.cameras.info()
        if not info:
            raise RuntimeError("camera info needs --camera-backend realsense")
        from control.realsense_direct import config_path
        return {"ok": True, "names": list(self.cameras.camera_names),
                "inhand_camera": self.inhand_camera, "config_path": str(config_path()),
                "cameras": info}

    # -- camera process control ------------------------------------------
    # Overridable with --camera-launch; the default matches start_all.sh.
    CAMERA_LAUNCH = "control/launch_cameras.launch.py"

    @staticmethod
    def camera_node_pids() -> list[int]:
        """PIDs of running realsense2_camera_node processes.

        Matched by executable via /proc/<pid>/exe. Matching by name fails --
        Linux truncates /proc/<pid>/comm to 15 chars ("realsense2_came") -- and
        matching the command line would also catch unrelated processes that
        merely mention the node.
        """
        pids = []
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            try:
                exe = os.readlink(f"/proc/{entry.name}/exe")
            except OSError:
                continue
            if os.path.basename(exe) == "realsense2_camera_node":
                pids.append(int(entry.name))
        return sorted(pids)

    def _launch_pids(self) -> list[int]:
        """PIDs of the `ros2 launch <camera launch file>` parents.

        Matched on the launch file's basename so this keeps working whichever
        launch file is in use (launch_cameras, launch_three_cameras, ...).
        """
        stem = os.path.basename(self.CAMERA_LAUNCH).replace(".launch.py", "")
        pids = []
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            try:
                with open(f"/proc/{entry.name}/cmdline", "rb") as fh:
                    cmdline = fh.read().decode("utf-8", "replace")
            except OSError:
                continue
            if stem in cmdline and "ros2" in cmdline:
                pids.append(int(entry.name))
        return sorted(pids)

    def cameras_status(self) -> dict:
        pids = self.camera_node_pids()
        return {"ok": True, "running": bool(pids), "node_pids": pids,
                "n_nodes": len(pids), "launch_pids": self._launch_pids()}

    def stop_cameras(self, timeout: float = 10.0) -> dict:
        """Stop the realsense nodes so the USB devices become claimable.

        The nodes -- not this server -- hold the cameras: realsense USB claims
        are exclusive, so realsense-viewer cannot open a device while they run.
        This server only subscribes to their ROS topics.
        """
        import signal

        before = self.camera_node_pids()
        targets = self._launch_pids() + before
        if not targets:
            return {"ok": True, "stopped": 0, "message": "no camera nodes were running"}

        for pid in targets:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

        deadline = time.time() + timeout
        while time.time() < deadline and self.camera_node_pids():
            time.sleep(0.2)

        remaining = self.camera_node_pids()
        if remaining:
            for pid in remaining:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(1.0)
            remaining = self.camera_node_pids()

        # Drop cached frames so the panel shows "no frame" instead of a stale
        # image from before the shutdown.
        try:
            self.cameras.clear_cache()
        except Exception:
            pass

        return {
            "ok": not remaining,
            "stopped": len(before) - len(remaining),
            "still_running": remaining,
            "message": ("cameras released" if not remaining
                        else f"{len(remaining)} node(s) would not exit"),
        }

    def start_cameras(self) -> dict:
        """Relaunch the camera nodes (the inverse of stop_cameras)."""
        import subprocess

        if self.camera_node_pids():
            return {"ok": True, "message": "cameras already running",
                    "n_nodes": len(self.camera_node_pids())}
        if not os.path.exists(self.CAMERA_LAUNCH):
            return {"ok": False, "error": f"{self.CAMERA_LAUNCH} not found "
                                          f"(run the server from the repo root)"}
        log = open("/tmp/crisp-camera-relaunch.log", "ab", buffering=0)
        subprocess.Popen(["ros2", "launch", self.CAMERA_LAUNCH],
                         stdout=log, stderr=log, start_new_session=True)
        return {"ok": True, "message": "launch started; cameras take ~20-40 s "
                                       "to come up", "log": "/tmp/crisp-camera-relaunch.log"}

    # -- pause -----------------------------------------------------------
    def set_paused(self, paused: bool) -> dict:
        was = self.paused
        self.paused = bool(paused)
        self.paused_at = time.time() if self.paused else None
        if was != self.paused:
            print("PAUSED — motion commands will be ignored" if self.paused
                  else "RESUMED — motion commands apply again")
        return self.pause_status()

    def pause_status(self) -> dict:
        return {
            "ok": True,
            "paused": self.paused,
            "paused_for_s": (None if not self.paused or self.paused_at is None
                             else round(time.time() - self.paused_at, 1)),
        }

    # -- control ---------------------------------------------------------
    def goto(self,
             position: np.ndarray,
             quat_xyzw: np.ndarray | None = None,
             use_move_to: bool = False,
             speed: float = 0.05,
             gripper: float | None = None) -> dict:
        """Move EE to target Cartesian pose.

        Args:
            position:   [x, y, z] in robot base frame.
            quat_xyzw:  optional orientation quaternion. If None, holds current.
            use_move_to:if True, uses robot.move_to (linear blocking move).
                        Otherwise, sets target via interpolated set_target stream.
            speed:      m/s (only used when use_move_to=True).
            gripper:    optional 0..1 gripper command (1=open, 0=close).
        """
        if self.ctrl_space != "cartesian":
            raise RuntimeError(
                "goto requires a cartesian --controller; this server is running "
                f"in '{self.ctrl_space}' space and pose targets are ignored")
        if self.paused:
            return {"ok": True, "paused": True, "applied": False}
        with self._goto_lock:
            current = self.robot.end_effector_pose
            current_pos = np.asarray(current.position, dtype=np.float64)
            current_orient = current.orientation

            target_pos = np.asarray(position, dtype=np.float64)
            target_orient = (R.from_quat(np.asarray(quat_xyzw, dtype=np.float64))
                             if quat_xyzw is not None else current_orient)

            if use_move_to and self.integral is None:
                self.robot.move_to(
                    pose=Pose(position=target_pos, orientation=target_orient),
                    speed=speed,
                )
            elif use_move_to:
                # The same straight line as robot.move_to, but through
                # _send_pose so the integral offset rides along. move_to
                # starts from the measured pose with no offset, which would
                # drop the correction for the length of the move.
                slerp = Slerp([0, 1], R.concatenate([current_orient, target_orient]))
                distance = float(np.linalg.norm(target_pos - current_pos))
                steps = max(int(distance / max(float(speed), 1e-3) * 50.0), 1)
                for s in range(1, steps + 1):
                    a = s / steps
                    self._send_pose((1 - a) * current_pos + a * target_pos, slerp(a))
                    time.sleep(0.02)
            else:
                # SLERP orientation, linear position; small delay between steps
                key_rots = R.concatenate([current_orient, target_orient])
                slerp = Slerp([0, 1], key_rots)
                steps = max(int(self.n_interpolation), 1)
                for s in range(1, steps + 1):
                    a = s / steps
                    pos_i = (1 - a) * current_pos + a * target_pos
                    orient_i = slerp(a)
                    self._send_pose(pos_i, orient_i)
                    time.sleep(0.01)

            if gripper is not None:
                self.gripper.set_target(float(np.clip(gripper, 0.0, 1.0)))

            new_pose = self.robot.end_effector_pose
            return {
                "ok": True,
                "ee_position": new_pose.position.tolist(),
                "ee_quat_xyzw": new_pose.orientation.as_quat().tolist(),
            }

    def servo(self,
              position: np.ndarray,
              quat_xyzw: np.ndarray | None = None) -> dict:
        """Publish a single target pose and return immediately.

        This is the endpoint a teleop or policy control loop should use. Unlike
        goto(), it takes no lock and runs no interpolation loop, so it does not
        block the caller for ~n_interpolation * 10 ms. Smoothing is the
        impedance controller's job.
        """
        # Symmetric with servo_joint: in joint space the Cartesian controller
        # is inactive and /target_pose has no consumer, so the command would be
        # silently dropped -- the arm just sits there while the gripper still
        # responds, which reads as "the spacemouse is broken".
        if self.ctrl_space != "cartesian":
            raise RuntimeError(
                "servo requires a cartesian --controller; this server is running "
                f"in '{self.ctrl_space}' space, where the cartesian controller "
                "is inactive and pose targets are ignored. Use servo_joint, or "
                "restart the server with --controller teleop or policy")
        target_orient = (R.from_quat(np.asarray(quat_xyzw, dtype=np.float64))
                         if quat_xyzw is not None
                         else self.robot.end_effector_pose.orientation)
        if self.takeover is not None and self.takeover.active:
            return {"ok": True, "takeover": True, "applied": False}
        if self.paused:
            # Do not publish a new target: the impedance controller keeps the
            # last one, so the arm holds rather than drifting or jumping.
            return {"ok": True, "paused": True, "applied": False}
        self._send_pose(position, target_orient)
        return {"ok": True, "applied": True}

    def servo_joint(self, q: np.ndarray) -> dict:
        """Publish a joint-position target and return immediately.

        The joint-space counterpart of servo(). Requires the joint impedance
        controller, i.e. the server started with --controller joint; the
        Cartesian controller ignores joint targets.
        """
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (7,):
            raise ValueError(f"expected 7 joint values, got shape {q.shape}")
        if self.ctrl_space != "joint":
            raise RuntimeError(
                "servo_joint requires --controller joint; this server is "
                f"running in '{self.ctrl_space}' space and the target would "
                "be ignored by the active controller"
            )
        if self.takeover is not None and self.takeover.active:
            # Accepted and dropped, like a pause: a policy loop should keep
            # running and re-planning against wherever the human has put the
            # arm, not crash halfway through a rollout.
            return {"ok": True, "takeover": True, "applied": False}
        if self.paused:
            return {"ok": True, "paused": True, "applied": False}
        self.robot.set_target_joint(q)
        return {"ok": True, "applied": True}

    def set_gripper(self, value: float) -> dict:
        """Command the gripper. 1.0 = open, 0.0 = closed.

        Also held while paused: a gripper that closes on a paused arm is as
        much of a surprise as one that moves.
        """
        if self.takeover is not None and self.takeover.active:
            # The operator's button owns the gripper during a takeover;
            # a policy closing it mid-intervention would fight them for it.
            return {"ok": True, "takeover": True, "applied": False}
        if self.paused:
            return {"ok": True, "paused": True, "applied": False}
        self.gripper.set_target(float(np.clip(value, 0.0, 1.0)))
        return {"ok": True, "gripper": float(np.clip(value, 0.0, 1.0))}

    def home(self) -> dict:
        """Home the robot, then restore the impedance controller.

        robot.home() leaves the joint_trajectory_controller active, so the
        impedance controller has to be switched back on before the next
        servo()/goto() call will do anything.
        """
        with self._goto_lock:
            self.gripper.set_target(1.0)
            self.robot.home()
            if self.integral is not None:
                # A new pose: the old offset and command no longer apply.
                with self._cmd_lock:
                    self._cmd_pose = None
                    self.integral.reset()
            self._switch_to_impedance_controller()
            self.robot.wait_until_ready()
            pose = self.robot.end_effector_pose
            return {
                "ok": True,
                "ee_position": pose.position.tolist(),
                "ee_quat_xyzw": pose.orientation.as_quat().tolist(),
            }

    def shutdown(self):
        self._integral_stop.set()
        # Release the cameras first: an un-stopped RealSense pipeline is what
        # leaves a device unopenable until it is physically replugged.
        try:
            self.observer.close()
        except Exception:
            pass
        try:
            self.cameras.destroy_node()
        except Exception:
            pass
        try:
            self.robot.shutdown()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Panel marks: lines and shapes drawn on the camera feeds in /panel
# ---------------------------------------------------------------------------
MARKS_FILE = Path(__file__).resolve().parent.parent / "config" / "panel_marks.json"
MARK_TYPES = ("line", "rect", "circle", "point", "free")
_marks_lock = threading.Lock()


def load_marks() -> dict:
    """{"marks": {camera: [shape, ...]}, "updated": unix time}. Coordinates are
    fractions of the image (u right, v down, 0..1), so they hold at any size."""
    try:
        import json
        data = json.loads(MARKS_FILE.read_text())
        return {"marks": dict(data.get("marks") or {}), "updated": data.get("updated")}
    except (OSError, ValueError):
        return {"marks": {}, "updated": None}


def save_marks(marks: dict) -> dict:
    import json

    clean = {}
    for cam, shapes in (marks or {}).items():
        keep = []
        for sh in shapes or []:
            if sh.get("type") not in MARK_TYPES:
                raise ValueError(f"unknown mark type {sh.get('type')!r}")
            out = {"type": sh["type"], "color": str(sh.get("color", "#ffd54f"))[:16]}
            if sh["type"] == "free":
                out["pts"] = [[float(u), float(v)] for u, v in sh["pts"]]
            else:
                out["a"] = [float(sh["a"][0]), float(sh["a"][1])]
                if sh["type"] != "point":
                    out["b"] = [float(sh["b"][0]), float(sh["b"][1])]
            keep.append(out)
        if keep:
            clean[str(cam)] = keep
    data = {"coordinates": "fractions of the image: u right, v down, 0..1; "
                           "a circle is centre a through point b",
            "updated": time.time(), "marks": clean}
    with _marks_lock:
        tmp = MARKS_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(MARKS_FILE)
    return {"marks": clean, "updated": data["updated"]}


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
def build_app(server: RobotServer) -> Flask:
    app = Flask(__name__)

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({
            "ok": True,
            "paused": getattr(server, "paused", False),
            "ctrl_space": getattr(server, "ctrl_space", None),
            "controller": getattr(getattr(server, "controller", None), "name", None),
            "task": getattr(server, "task", None),
            "feedforward_force": getattr(server, "ff_force", None),
            "integral": (server.integral.status()
                         if getattr(server, "integral", None) is not None else None),
            "cameras": getattr(server, "camera_names", []),
            "inhand_camera": getattr(server, "inhand_camera", None),
            "takeover": server.takeover_status(),
        })

    def _fail(exc):
        import traceback
        traceback.print_exc()      # the response carries only repr(exc)
        return jsonify({"ok": False, "error": repr(exc)}), 500

    @app.route("/get_obs", methods=["GET", "POST"])
    def get_obs():
        try:
            body = request.get_json(silent=True) or {}
            return jsonify(server.get_obs(
                include_depth=bool(body.get("include_depth", True))))
        except Exception as e:
            return _fail(e)

    @app.route("/get_state", methods=["GET", "POST"])
    def get_state():
        try:
            return jsonify(server.get_state())
        except Exception as e:
            return _fail(e)

    @app.route("/goto", methods=["POST"])
    def goto():
        body = request.get_json(force=True)
        try:
            return jsonify(server.goto(
                position=as_vector(body["position"]),
                quat_xyzw=as_vector(body.get("quat_xyzw")),
                use_move_to=bool(body.get("use_move_to", False)),
                speed=float(body.get("speed", 0.05)),
                gripper=body.get("gripper"),
            ))
        except Exception as e:
            return _fail(e)

    @app.route("/servo", methods=["POST"])
    def servo():
        body = request.get_json(force=True)
        try:
            return jsonify(server.servo(
                position=as_vector(body["position"]),
                quat_xyzw=as_vector(body.get("quat_xyzw")),
            ))
        except Exception as e:
            return _fail(e)

    @app.route("/servo_joint", methods=["POST"])
    def servo_joint():
        body = request.get_json(force=True)
        try:
            return jsonify(server.servo_joint(as_vector(body["q"])))
        except Exception as e:
            return _fail(e)

    @app.route("/set_gripper", methods=["POST"])
    def set_gripper():
        body = request.get_json(force=True)
        try:
            return jsonify(server.set_gripper(float(body["value"])))
        except Exception as e:
            return _fail(e)

    @app.route("/panel", methods=["GET"])
    def panel():
        html = Path(__file__).with_name("panel.html").read_text()
        return Response(html, mimetype="text/html")

    @app.route("/camera/<cam>.jpg", methods=["GET"])
    def camera(cam):
        if cam not in server.camera_names:
            return jsonify({"ok": False,
                            "error": f"unknown camera {cam!r}",
                            "available": server.camera_names}), 404
        try:
            quality = int(request.args.get("q", 70))
            jpeg = server.camera_jpeg(cam, quality=quality)
        except Exception as e:
            return _fail(e)
        if jpeg is None:
            return jsonify({"ok": False, "error": f"{cam} has no frame yet"}), 503
        return Response(jpeg, mimetype="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @app.route("/stereo", methods=["GET"])
    def stereo():
        cams = [c for c in request.args.get("cams", "").split(",") if c]
        unknown = [c for c in cams if c not in server.camera_names]
        if unknown:
            return jsonify({"ok": False, "error": f"unknown camera(s) {unknown}",
                            "available": server.camera_names}), 404
        try:
            data, served = server.stereo_npz(cams or None)
        except Exception as e:
            return _fail(e)
        if not served:
            return jsonify({"ok": False, "error": "no camera has fresh IR frames: IR needs "
                            "--camera-backend realsense and `ir: true` in config/cameras.yaml"}), 503
        return Response(data, mimetype="application/octet-stream",
                        headers={"Cache-Control": "no-store"})

    @app.route("/frames", methods=["GET"])
    def frames():
        a = request.args
        split = lambda key: [c for c in a.get(key, "").split(",") if c]
        cams = split("cams")
        unknown = [c for c in cams + split("ir") if c not in server.camera_names]
        if unknown:
            return jsonify({"ok": False, "error": f"unknown camera(s) {unknown}",
                            "available": server.camera_names}), 404
        try:
            data, served = server.frames_npz(
                cams or None, split("ir") if "ir" in a else None, a.get("wait_cam"),
                int(a["after"]) if "after" in a else None, float(a.get("timeout", 0.0)))
        except Exception as e:
            return _fail(e)
        if not served:
            return jsonify({"ok": False, "error": "no camera has a fresh frame"}), 503
        return Response(data, mimetype="application/octet-stream",
                        headers={"Cache-Control": "no-store"})

    @app.route("/cameras/info", methods=["GET", "POST"])
    def cameras_info():
        try:
            return jsonify(server.cameras_info())
        except Exception as e:
            return _fail(e)

    @app.route("/robot/config", methods=["GET", "POST"])
    def robot_config():
        try:
            return jsonify(server.robot_config())
        except Exception as e:
            return _fail(e)

    @app.route("/marks", methods=["GET", "POST"])
    def marks():
        try:
            if request.method == "POST":
                body = request.get_json(force=True)
                return jsonify({"ok": True, **save_marks(body.get("marks"))})
            return jsonify({"ok": True, **load_marks()})
        except Exception as e:
            return _fail(e)

    @app.route("/takeover", methods=["GET", "POST"])
    def takeover():
        try:
            if request.method == "GET":
                return jsonify(server.takeover_status())
            body = request.get_json(silent=True) or {}
            return jsonify(server.set_takeover(bool(body.get("on", True))))
        except Exception as e:
            # A readable reason beats Flask's 500 page: this is the endpoint a
            # panel button calls, and the panel shows what comes back.
            return jsonify({"active": False, "error": repr(e)}), 200

    @app.route("/overlay", methods=["GET", "POST"])
    def overlay():
        frame = (request.args.get("frame")
                 or (request.get_json(silent=True) or {}).get("frame")
                 or "fingertip")
        if frame not in ("fingertip", "ee"):
            return jsonify({"ok": False,
                            "error": f"frame must be fingertip or ee, got {frame!r}"}), 400
        return jsonify(server.tool_overlay(frame))

    @app.route("/cameras/status", methods=["GET", "POST"])
    def cameras_status():
        try:
            status = server.cameras_status()
            status["names"] = server.camera_names
            status["inhand_camera"] = server.inhand_camera
            status["frames"] = server.cameras.status()
            status["fresh"] = server.cameras.ready_cameras()
            status["stale"] = server.cameras.stale_cameras()
            # `running` counts processes; a node can be alive while its camera
            # has silently dropped off the bus, so report both.
            status["healthy"] = (bool(status["names"])
                                 and not status["stale"])
            return jsonify(status)
        except Exception as e:
            return _fail(e)

    @app.route("/cameras/stop", methods=["POST"])
    def cameras_stop():
        try:
            return jsonify(server.stop_cameras())
        except Exception as e:
            return _fail(e)

    @app.route("/cameras/start", methods=["POST"])
    def cameras_start():
        try:
            return jsonify(server.start_cameras())
        except Exception as e:
            return _fail(e)

    @app.route("/tune", methods=["GET", "POST"])
    def tune():
        try:
            if request.method == "GET":
                return jsonify(server.tune_status())
            return jsonify(server.tune(request.get_json(force=True)))
        except (ValueError, HomePoseError) as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        except Exception as e:
            return _fail(e)

    @app.route("/pause", methods=["POST"])
    def pause():
        try:
            return jsonify(server.set_paused(True))
        except Exception as e:
            return _fail(e)

    @app.route("/resume", methods=["POST"])
    def resume():
        try:
            return jsonify(server.set_paused(False))
        except Exception as e:
            return _fail(e)

    @app.route("/pause", methods=["GET"])
    def pause_state():
        try:
            return jsonify(server.pause_status())
        except Exception as e:
            return _fail(e)

    @app.route("/home", methods=["POST"])
    def home():
        try:
            return jsonify(server.home())
        except Exception as e:
            return _fail(e)

    return app


def parse_camera_serials(text: str | None) -> dict:
    """'cam1=SERIAL@848x480[+depth],...' -> {name: {serial, width, height, depth}}.

    Depth is off unless '+depth' is given, which matches the launch file's
    default for the ROS backend. Without this the two backends disagreed: the
    launch file could turn depth off, the direct backend always turned it on.
    """
    if not text:
        return {}
    out = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"--camera-serials: expected name=serial[@WxH], got {part!r}")
        name, rest = part.split("=", 1)
        cfg = {"depth": False}
        if rest.endswith("+depth"):
            cfg["depth"] = True
            rest = rest[: -len("+depth")]
        if "@" in rest:
            rest, res = rest.split("@", 1)
            if "x" not in res:
                raise ValueError(f"--camera-serials: expected WxH after '@', got {res!r}")
            w, h = res.split("x", 1)
            cfg["width"], cfg["height"] = int(w), int(h)
        cfg["serial"] = rest
        out[name.strip()] = cfg
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Pure robot+camera HTTP server")
    p.add_argument("--cameras", default=None,
                   help="Comma-separated camera names, e.g. cam1,cam4. "
                        "Default: auto-discover from the ROS graph.")
    p.add_argument("--camera-backend", choices=["realsense", "ros"], default="realsense",
                   help="'realsense' (default) opens the devices directly via "
                        "the SDK, configured by config/cameras.yaml: no camera "
                        "launch needed, and a stalled device can be reset. "
                        "'ros' subscribes to camera topics instead, which is "
                        "what other ROS consumers such as the recorder need. "
                        "Only one process may own a device, so the two are "
                        "mutually exclusive.")
    p.add_argument("--camera-serials", default=None,
                   help="for --camera-backend realsense: "
                        "name=serial@WxH[+depth][,...]  e.g. "
                        "cam1=239222303046@848x480,cam4=218722271574@480x270. "
                        "Depth is off unless +depth, matching the launch file.")
    p.add_argument("--takeover-speed", type=float, default=1.0, metavar="X",
                   help="scale the spacemouse gain used by the panel's Take "
                        "over button. 1.0 is exactly what "
                        "deploy/deploy_spacemouse.py uses")
    p.add_argument("--inhand-camera", default=None,
                   help="Which camera is the in-hand one "
                        "(default: inhand_camera from config/cameras.yaml)")
    p.add_argument("--controller", default=None, metavar="NAME",
                   help="Which controller to run, by its name in "
                        "config/controllers.yaml, e.g. teleop, policy, joint. "
                        "Each names a control space (cartesian or joint) and "
                        "the parameter file loaded onto it. Default: that "
                        "file's `default`. List: python -m control.controllers")
    p.add_argument("--ft-sensor-on", action="store_true",
                   help="Require FT sensor msgs before becoming ready")
    p.add_argument("--home", action="store_true",
                   help="Move the arm to its home pose at startup. Off by "
                        "default: starting a server should not move hardware.")
    p.add_argument("--no-home", action="store_true",
                   help=argparse.SUPPRESS)  # accepted for compatibility; now the default
    p.add_argument("--task", default=None, metavar="NAME",
                   help="Use the home pose from config/tasks/NAME.yaml "
                        "(capture one with: python -m control.home_pose "
                        "--task NAME). Default: config/home_pose.yaml")
    p.add_argument("--ff-force-z", type=float, default=None, metavar="N",
                   help="Constant upward feedforward force in newtons, to "
                        "cancel unmodelled payload weight (cartesian only). "
                        "Overrides the z of feedforward_force in the task "
                        "file. Default: the task file's value, else 0")
    p.add_argument("--integral", action="store_true",
                   help="Software integral term on x, y and z: shift the pose "
                        "sent to the controller until the measured pose sits "
                        "on the commanded one, removing the steady offset. "
                        "Settings come from an `integral:` block in the task "
                        "file (which also turns it on by itself, and may "
                        "limit the axes), else the defaults in "
                        "control/integral_offset.py.")
    p.add_argument("--camera-launch", default=None,
                   help="ros2 launch file used by /cameras/start "
                        "(default: control/launch_cameras.launch.py)")
    p.add_argument("--gripper-stroke-mm", type=float, default=85.0,
                   help="Full-open gripper stroke, for the panel's mm readout")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=7000)
    return p.parse_args()


def _install_signal_handlers(get_server):
    """Exit cleanly on SIGTERM/SIGINT.

    Without this the process relies on the default disposition, and a
    supervisor is left escalating to SIGKILL. That matters beyond tidiness:
    SIGKILL gives the RealSense pipelines no chance to stop, which is a
    reliable way to leave a camera wedged until it is replugged.
    """
    import signal

    state = {"stopping": False}

    def handler(signum, _frame):
        name = signal.Signals(signum).name
        if state["stopping"]:
            print(f"\n{name} again — exiting immediately")
            os._exit(1)
        state["stopping"] = True
        print(f"\n{name} received; releasing cameras and shutting down...")
        server = get_server()
        if server is not None:
            try:
                server.shutdown()
            except Exception as e:
                print(f"  shutdown error (continuing): {e!r}")
        try:
            rclpy.shutdown()
        except Exception:
            pass
        os._exit(0)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, handler)


def main():
    args = parse_args()
    # Fail on a bad controller now, before ROS or the robot are touched.
    try:
        chosen = load_controller(args.controller)
    except ControllerError as e:
        raise SystemExit(f"--controller: {e}")
    print(f"Controller: {chosen.name} ({chosen.space})  {chosen.file}")
    if args.task is not None:
        # Fail on a bad task name now, before ROS or the robot are touched.
        try:
            load_task_home(args.task)
            load_task_feedforward_force(args.task)
            parse_settings(load_task_setting(args.task, "integral"))
        except Exception as e:
            raise SystemExit(f"--task {args.task}: {e}")
    if args.ff_force_z is not None:
        try:
            validate_feedforward_force([0.0, 0.0, args.ff_force_z], "--ff-force-z")
        except Exception as e:
            raise SystemExit(str(e))
    rclpy.init()
    server = None
    _install_signal_handlers(lambda: server)
    try:
        server = RobotServer(
            cameras=([c.strip() for c in args.cameras.split(",") if c.strip()]
                     if args.cameras else None),
            inhand_camera=args.inhand_camera,
            camera_backend=args.camera_backend,
            camera_serials=parse_camera_serials(args.camera_serials),
            controller=args.controller,
            takeover_speed=args.takeover_speed,
            task=args.task,
            ff_force_z=args.ff_force_z,
            integral=args.integral,
            ft_sensor=args.ft_sensor_on,
            do_home=args.home and not args.no_home,
            gripper_stroke_mm=args.gripper_stroke_mm,
        )
        if args.camera_launch:
            server.CAMERA_LAUNCH = args.camera_launch
        app = build_app(server)
        shown = "localhost" if args.host in ("0.0.0.0", "") else args.host
        print(f"Listening on http://{args.host}:{args.port}")
        print(f"Panel:        http://{shown}:{args.port}/panel")
        app.run(host=args.host, port=args.port,
                debug=False, threaded=True, use_reloader=False)
    finally:
        if server is not None:
            server.shutdown()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
