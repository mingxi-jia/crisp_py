"""Robot-side client for the egoNPC sphere policy.

Same shape as deploy/pi05/policy.py's Pi05DroidPolicy -- ``reset()``,
``needs_inference``, ``predict_action(obs)`` -- so the control loop reads the
same. The model itself runs in deploy/sphere_policy_server.py; this side turns
robot-server observations into the request that server expects, and the
cam4 poses that come back into TCP targets the Cartesian controller can take.

Timing (the part that is easy to get wrong)
    One call to predict_action = one control tick = one training tick, ~133 ms.
    Every call pushes the arm's current cam4 pose and the gripper command in
    force into a two-deep history, because the policy's two observation steps
    are [previous tick, this tick]. A loop that calls predict_action at a rate
    other than the training tick changes what "previous" means.

    The server returns 8 steps: action[0] is the pose at the current tick
    (training action rows start at t-1, and predict_action returns from row
    n_obs_steps-1), action[1..7] the next seven ticks. action[0] is skipped
    by default -- executing it would spend a tick holding still.

See deploy/sphere/preprocess.py for the frames and conventions.
"""

import collections
import dataclasses

import numpy as np
from scipy.spatial.transform import Rotation

from deploy.sphere import preprocess as pp


class StaleCameraError(RuntimeError):
    """A camera the policy needs has no fresh frame."""


class UnsafeActionError(RuntimeError):
    """The policy asked for something the safety checks refuse outright."""


@dataclasses.dataclass
class SphereAction:
    """One tick's command, converted for this robot."""

    tcp_position: np.ndarray        # (3,) fr3_hand_tcp target in the robot base [m]
    tcp_quat_xyzw: np.ndarray       # (4,)
    gripper: float                  # crisp: 1.0 open, 0.0 closed
    raw: np.ndarray                 # (10,) the policy's step: cam4 pose in W + grip
    step_m: float                   # commanded translation this tick, after limits
    step_rad: float
    limited: tuple = ()             # which safety limits changed the target


def resolve_dropped(conf: dict, names) -> tuple:
    """Cameras to mask: the config's drop_cameras + names. Calibration names work too (cam3 = agentview)."""
    names = [*(conf.get("drop_cameras") or []), *names]
    cams = conf["side_cameras"] + [conf["wrist_camera"]]
    alias = {c["name"]: c["name"] for c in cams} | {c["calibration"]: c["name"] for c in cams}
    unknown = [n for n in names if n not in alias]
    if unknown:
        raise ValueError(f"unknown camera {unknown}; choose from {sorted(alias)}")
    dropped = tuple(dict.fromkeys(alias[n] for n in names))
    if len(dropped) == len(cams):
        raise ValueError("cannot drop every camera: the policy would see nothing")
    return dropped


def _rot_angle(R_a: np.ndarray, R_b: np.ndarray) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(R_a.T @ R_b).as_rotvec()))


class SpherePolicy:
    """Builds requests, queries the server, turns chunks into TCP targets."""

    def __init__(self, conf: dict, repo_root: str, table_z: float,
                 host: str = "localhost", port: int = 8001,
                 exec_steps: int | None = None, speed_scale: float | None = None,
                 max_step_m: float | None = None, max_step_rad: float | None = None,
                 jpeg: bool = True, connect: bool = True, drop_cameras=(), instruction: str | None = None):
        import os

        self.conf = conf
        # This run's instruction, sent with every request (overrides the server's default); None = the server's.
        self.instruction = (instruction or "").strip() or None
        # A vit_drop checkpoint: also send which pixels the robot mask removed (side_body).
        self.send_body = bool((conf.get("robot_mask") or {}).get("attention_mask"))
        calib_path = pp.CAMERA_INFO
        self.calib_path = calib_path
        self.calib_hash = pp.calib_hash(calib_path)
        C = pp.load_calib(calib_path)
        max_depth = float(conf.get("max_depth_m", 1.5))

        self.side_names = [c["name"] for c in conf["side_cameras"]]
        side_calib = [C[c["calibration"]] for c in conf["side_cameras"]]
        for c, cal in zip(conf["side_cameras"], side_calib):
            if cal["frame"] != "base":
                raise ValueError(f"{c['calibration']}: a side camera must be calibrated "
                                 f"in the robot base, got frame {cal['frame']!r}")
        self.side_prep = [pp.CameraPrep(cal, max_depth) for cal in side_calib]
        self.E_base_side = [cal["E"] for cal in side_calib]

        w = conf["wrist_camera"]
        self.wrist_name = w["name"]
        wcal = C[w["calibration"]]
        if wcal["frame"] != "fr3_hand_tcp":
            raise ValueError(f"{w['calibration']}: expected frame fr3_hand_tcp, got {wcal['frame']!r}")
        self.wrist_prep = pp.CameraPrep(wcal, max_depth, centre=True, fov_deg=w.get("fov_deg"))
        self.T_tcp_cam4 = wcal["E"]

        # A policy that reads the in-hand image at BOTH observation ticks (the UMI baseline): the loop hands over the
        # frame of the tick before each inference (wants_prev_wrist / note_prev_wrist) and the request carries it.
        self.wrist_history = bool(conf.get("wrist_history"))
        self.jpeg = jpeg
        self.dropped = resolve_dropped(conf, drop_cameras)
        self.set_table_z(table_z)

        self.exec_steps = int(exec_steps if exec_steps is not None else conf.get("exec_steps", 7))
        if not 1 <= self.exec_steps <= 7:
            raise ValueError("exec_steps must be 1..7 (action[1..7])")
        self.speed_scale = float(speed_scale if speed_scale is not None else conf.get("speed_scale", 1.0))
        self.max_step_m = float(max_step_m if max_step_m is not None else conf.get("max_step_m", 0.03))
        self.max_step_rad = float(max_step_rad if max_step_rad is not None else conf.get("max_step_rad", 0.15))
        self.max_chunk_jump_m = float(conf.get("max_chunk_jump_m", 0.30))
        ws = conf.get("workspace") or {}
        self.workspace = {k: tuple(map(float, ws[k])) for k in "xyz" if k in ws}

        from control.kinematics import fingertip_offset_matrix
        self.T_tcp_tip = fingertip_offset_matrix()

        self.client = None
        self.server_metadata = {}
        if connect:
            self._connect(host, port)

        self.n_inferences = 0
        self.last_inference_ms = None
        self.last_request = None
        self.last_response = None
        self.reset()

    # -- connection ------------------------------------------------------
    def _connect(self, host, port):
        import socket

        probe = socket.socket()
        probe.settimeout(3.0)
        try:
            probe.connect((host if host != "0.0.0.0" else "127.0.0.1", int(port)))
        except OSError as e:
            raise ConnectionError(
                f"no sphere policy server at {host}:{port} ({e}). Start it first:\n"
                f"    python -m deploy.sphere_policy_server --port {port}") from e
        finally:
            probe.close()
        from openpi_client import websocket_client_policy

        self.client = websocket_client_policy.WebsocketClientPolicy(host, port)
        self.server_metadata = self.client.get_server_metadata() or {}
        if self.server_metadata.get("policy") != "sphere":
            raise ConnectionError(f"{host}:{port} is not a sphere policy server "
                                  f"(metadata: {self.server_metadata})")
        want, have = self.conf.get("task"), self.server_metadata.get("task")
        if want and have != want:
            raise ConnectionError(f"task mismatch: this config is for {want!r} but the server at "
                                  f"{host}:{port} is running {have!r}. Start it with the same --config.")
        if float(self.server_metadata.get("vit_drop") or 0) > 0 and not self.send_body:
            raise ConnectionError("the server's checkpoint trained with vit_drop (robot patches dropped inside the image "
                                  "encoder) but this config has no robot_mask block with attention_mask: true")
        if self.instruction and not self.server_metadata.get("language"):
            raise ConnectionError("--instruction was given but the server's checkpoint takes no instruction "
                                  "(no text encoder), or the server predates per-request instructions: restart it")
        if not self.instruction and self.server_metadata.get("language") and not self.server_metadata.get("instruction"):
            raise ConnectionError("this checkpoint has no fixed instruction (trained on per-episode ones): pass "
                                  "--instruction \"...\" here, or set `instruction:` in the config and restart the server")
        if bool(self.server_metadata.get("wrist_history")) != self.wrist_history:
            raise ConnectionError(f"wrist_history: the server's checkpoint says {bool(self.server_metadata.get('wrist_history'))} "
                                  f"(does it read the in-hand image at two ticks?) but this config says {self.wrist_history}")
        n_srv = self.server_metadata.get("n_side")
        if n_srv is not None and int(n_srv) != len(self.side_names):
            raise ConnectionError(f"the server's checkpoint takes {n_srv} side cameras but this config lists "
                                  f"{len(self.side_names)} ({' '.join(self.side_names)}).")
        remote = self.server_metadata.get("calib_hash")
        if remote and remote != self.calib_hash:
            raise ConnectionError(
                f"calibration mismatch: server loaded {remote}, this side {self.calib_hash} "
                f"({self.calib_path}). Both must read the same file.")

    # -- frames ----------------------------------------------------------
    def set_table_z(self, table_z: float):
        self.table_z = float(table_z)
        S = pp.shift_T(self.table_z)
        self.E_W_side = [S @ E for E in self.E_base_side]

    def cam4_W(self, state) -> np.ndarray:
        return pp.cam4_W_from_tcp(state.ee_position, state.ee_quat_xyzw,
                                  self.T_tcp_cam4, self.table_z)

    def tcp_T(self, state) -> np.ndarray:
        return pp.pose_to_T(state.ee_position, state.ee_quat_xyzw)

    # -- lifecycle -------------------------------------------------------
    def reset(self, gripper: float = 1.0):
        """New rollout. `gripper` is the crisp command now in force (1 = open)."""
        self._chunk = None
        self._chunk_pred = None
        self._chunk_index = 0
        self._history = collections.deque(maxlen=2)
        self._grip_cmd = float(gripper)
        self._target = None
        self._prev_wrist = None
        if self.client is not None:
            self.client.infer({"reset": True})

    @property
    def needs_inference(self) -> bool:
        return self._chunk is None or self._chunk_index >= len(self._chunk)

    @property
    def wants_prev_wrist(self) -> bool:
        """True on the last tick of a chunk, i.e. the tick before the next inference (wrist_history configs only)."""
        return (self.wrist_history and self._chunk is not None and self._chunk_index == len(self._chunk) - 1
                and self.wrist_name not in self.dropped)

    def note_prev_wrist(self, rgb):
        """The in-hand colour frame (480x270 uint8 RGB) of this tick; None if the camera had none."""
        self._prev_wrist = None if rgb is None else self.wrist_prep.rgb(rgb, jpeg=self.jpeg)

    @property
    def chunk_index(self) -> int:
        return self._chunk_index

    @property
    def last_plan_W(self) -> np.ndarray | None:
        """The last action_pred (16, 10), cam4 poses in W."""
        return self._chunk_pred

    # -- request ---------------------------------------------------------
    def _frame(self, obs, name, depth=False):
        frame = obs.cameras.get(name) if hasattr(obs, "cameras") else None
        img = None if frame is None else (frame.depth if depth else frame.rgb)
        if img is None:
            what = "depth" if depth else "colour"
            age = None if frame is None else frame.age_s
            state = ("STALE, last frame %.1fs ago" % age) if (frame is not None and frame.stale and age) \
                else "no frame"
            raise StaleCameraError(
                f"{name} {what}: {state}. Ready: {getattr(obs, 'ready_cameras', None) or 'none'}"
                + ((". Side cameras need IR pairs (ir: true) for FFS depth" if self.conf.get("side_depth") == "ffs"
                    else ". This policy needs sensor depth, which config/cameras.yaml does not stream") if depth else ""))
        return img

    def build_request(self, obs) -> dict:
        """RobotObs -> the server's request (see deploy/sphere_policy_server.py)."""
        if not hasattr(obs, "cameras"):
            raise RuntimeError(
                f"an inference is due but this is a {type(obs).__name__} without "
                f"camera frames; fetch get_obs() whenever needs_inference is True")
        if len(self._history) == 0:
            raise RuntimeError("history is empty: push the tick before building a request")
        side_rgb, side_depth, side_K, side_body = [], [], [], []
        blank = np.zeros((3, pp.SIZE, pp.SIZE), np.float32)
        for name, prep in zip(self.side_names, self.side_prep):
            side_K.append(prep.K)
            if name in self.dropped:    # as the dataset fills a missing camera; side_valid masks it
                side_rgb.append(blank)
                side_depth.append(np.zeros((pp.SIZE, pp.SIZE), np.float32))
                side_body.append(np.zeros((pp.SIZE, pp.SIZE), np.float32))
                continue
            side_rgb.append(prep.rgb(self._frame(obs, name), jpeg=self.jpeg))
            d_mm = prep.depth_mm(self._frame(obs, name, depth=True))
            side_depth.append(d_mm.astype(np.float32) / 1000.0)
            # body_mask_shard.py: body = valid depth in the unmasked 224 image that the masked one lost.
            raw = getattr(obs.cameras[name], "depth_unmasked", None)
            side_body.append(np.zeros((pp.SIZE, pp.SIZE), np.float32) if raw is None
                             else ((prep.depth_mm(raw) > 0) & (d_mm == 0)).astype(np.float32))
        wrist_dropped = self.wrist_name in self.dropped
        wrist = blank if wrist_dropped else self.wrist_prep.rgb(self._frame(obs, self.wrist_name), jpeg=self.jpeg)

        hist = list(self._history)
        if len(hist) == 1:           # rollout start: the dataset clamps t-1 to t
            hist = hist * 2
        pos = np.stack([h[0][:3, 3] for h in hist])
        quat = np.stack([Rotation.from_matrix(h[0][:3, :3]).as_quat() for h in hist])
        grip = np.array([pp.policy_grip_from_crisp(h[1]) for h in hist])
        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
        body = {"side_body": f32(np.stack(side_body))} if self.send_body else {}
        if self.instruction:
            body["instruction"] = self.instruction
        if self.wrist_history:      # rollout start (or a missed frame): the dataset clamps t-1 to t
            body["wrist_rgb_prev"] = f32(wrist if self._prev_wrist is None else self._prev_wrist)
            self._prev_wrist = None
        return {
            **body,
            "side_rgb": f32(np.stack(side_rgb)),
            "side_depth": f32(np.stack(side_depth)),
            "side_K": f32(np.stack(side_K)),
            "side_E": f32(np.stack(self.E_W_side)),
            "side_valid": f32([n not in self.dropped for n in self.side_names]),
            "wrist_rgb": f32(wrist),
            "has_wrist": f32([not wrist_dropped]),
            "eef_pos": f32(pos),
            "eef_quat": f32(quat),
            "gripper_cmd": f32(grip),
        }

    # -- policy ----------------------------------------------------------
    def push_tick(self, state):
        """Record this tick's cam4 pose and the gripper command in force."""
        self._history.append((self.cam4_W(state), self._grip_cmd))

    def tcp_from_action(self, a10: np.ndarray) -> np.ndarray:
        """One policy step (cam4 in W) -> fr3_hand_tcp in the robot base, 4x4."""
        return pp.tcp_base_from_cam4_W(pp.action_to_T(a10), self.T_tcp_cam4, self.table_z)

    def infer(self, obs) -> dict:
        import time

        if self.client is None:
            raise RuntimeError("not connected to a policy server (connect=False)")
        request = self.build_request(obs)
        self.last_request = request
        start = time.perf_counter()
        response = self.client.infer(request)
        self.last_inference_ms = (time.perf_counter() - start) * 1000.0
        self.n_inferences += 1
        self.last_response = response
        action = np.asarray(response["action"], dtype=np.float64)
        pred = np.asarray(response["action_pred"], dtype=np.float64)
        if action.shape != (8, 10) or pred.shape != (16, 10):
            raise RuntimeError(f"expected action (8, 10) and action_pred (16, 10), "
                               f"got {action.shape} and {pred.shape}")
        return {"action": action, "action_pred": pred}

    def predict_action(self, obs) -> SphereAction:
        """This tick's command. Call exactly once per control tick."""
        self.push_tick(obs)
        T_now = self.tcp_T(obs)
        if self.needs_inference:
            out = self.infer(obs)
            chunk = out["action"][1:1 + self.exec_steps]
            first = self.tcp_from_action(chunk[0])
            jump = float(np.linalg.norm(first[:3, 3] - T_now[:3, 3]))
            if jump > self.max_chunk_jump_m:
                raise UnsafeActionError(
                    f"the chunk's first waypoint is {jump:.3f} m from the arm "
                    f"(limit {self.max_chunk_jump_m} m). Wrong table_z, calibration or frame?")
            self._chunk, self._chunk_pred, self._chunk_index = chunk, out["action_pred"], 0
        a = self._chunk[self._chunk_index]
        self._chunk_index += 1

        T_goal = self.tcp_from_action(a)
        # Steps are limited from the last COMMANDED target (the loop
        # interpolates from there too); the measured pose only seeds it.
        T_cmd, step_m, step_rad, limited = self._limit(self._target if self._target is not None else T_now,
                                                       T_goal)
        self._target = T_cmd
        self._grip_cmd = pp.crisp_from_policy_grip(a[9])
        pos, quat = pp.T_to_pose(T_cmd)
        return SphereAction(tcp_position=pos, tcp_quat_xyzw=quat, gripper=self._grip_cmd,
                            raw=a, step_m=step_m, step_rad=step_rad, limited=tuple(limited))

    # -- safety ----------------------------------------------------------
    def _limit(self, T_prev: np.ndarray, T_goal: np.ndarray):
        """Scale and cap the step from T_prev toward T_goal, then box the fingertip."""
        limited = []
        dp = T_goal[:3, 3] - T_prev[:3, 3]
        rv = Rotation.from_matrix(T_prev[:3, :3].T @ T_goal[:3, :3]).as_rotvec()
        dp, rv = dp * self.speed_scale, rv * self.speed_scale
        n = float(np.linalg.norm(dp))
        if n > self.max_step_m:
            dp *= self.max_step_m / n
            limited.append("max_step_m")
        a = float(np.linalg.norm(rv))
        if a > self.max_step_rad:
            rv *= self.max_step_rad / a
            limited.append("max_step_rad")
        T = np.eye(4)
        T[:3, :3] = T_prev[:3, :3] @ Rotation.from_rotvec(rv).as_matrix()
        T[:3, 3] = T_prev[:3, 3] + dp
        if self.workspace:
            tip = (T @ self.T_tcp_tip)[:3, 3]
            clipped = tip.copy()
            for i, k in enumerate("xyz"):
                if k in self.workspace:
                    lo, hi = self.workspace[k]
                    clipped[i] = np.clip(clipped[i], lo, hi)
            if not np.allclose(clipped, tip):
                T[:3, 3] += clipped - tip      # move the whole tool, keep its orientation
                limited.append("workspace")
        step_m = float(np.linalg.norm(T[:3, 3] - T_prev[:3, 3]))
        step_rad = _rot_angle(T_prev[:3, :3], T[:3, :3])
        return T, step_m, step_rad, limited
