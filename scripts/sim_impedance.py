#!/usr/bin/env python3
"""Push the Franka flange in simulation and watch a CRISP impedance config react.

Answers "what does this controller file do when a hand pushes the arm with
F newtons for T seconds?" without touching the robot. Typical uses: tuning
the free-drive damping in config/control/fci_programming.yaml, or comparing it
against a tracking config such as policy_cartesian_impedance.yaml.

    # 10 N along +x for 0.5 s, compare two configs, plots + 3D replay
    python scripts/sim_impedance.py config/control/fci_programming.yaml \\
        config/control/policy_cartesian_impedance.yaml \\
        --force 10 --duration 0.5 --direction x --viewer

    # try a value without editing the file
    python scripts/sim_impedance.py config/control/fci_programming.yaml \\
        --set task.d_pos_x=20 --set task.d_pos_y=20 --set task.d_pos_z=20

    # live: keys 1-6 push +x -x +y -y +z -z, R resets, ctrl+right-drag pushes
    python scripts/sim_impedance.py config/control/fci_programming.yaml --interactive

Run it in the ros_env conda env (mujoco 3.2.7, matplotlib, pyyaml).

WHAT IS MODELLED
  Controller: a line-by-line port of crisp_controllers CartesianController::
  update() (upstream utiasDSL/crisp_controllers @ 0279dc8): EMA filters on q,
  dq, q_ref and the output torque; error in LOCAL or world frame with
  error_clip; d = 2*sqrt(k) whenever d <= 0; the stiffness clamp
  (variable_max_stiffness 900 / 60); the kinematic / dynamic / none nullspace
  projector with nullspace.max_tau; joint limit repulsion (always on, as in
  upstream: the `enabled` flag is never read); the friction model; Coriolis;
  optional gravity; operational space; max_delta_tau rate limiting. Parameters
  the YAML leaves out take the upstream defaults, as on the robot.

  Robot: MuJoCo Menagerie FR3, plus the tool stack declared in
  scripts/set_franka_load.sh (1.3 kg, COM 85.5 mm past the flange). Gravity is
  cancelled the way the Franka does it, from the DECLARED load
  (--declared-load lets you test a wrong one). Joint friction follows CRISP's
  own friction model by default, so use_friction: true cancels it exactly.
  Control runs at 1 kHz, physics at 2 kHz.

  Not modelled: the Franka's inner torque loop and sensor filtering, network
  jitter, contact. The free-space response depends mostly on inertia, damping
  and friction, which are modelled; take absolute numbers as +-30%.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MJCF = Path.home() / ".cache/robot_descriptions/mujoco_menagerie/franka_fr3/fr3.xml"
HOME_POSE = REPO / "config/home_pose.yaml"
NJ = 7
JOINTS = [f"fr3_joint{i}" for i in range(1, NJ + 1)]

CTRL_DT = 0.001      # CRISP runs in ros2_control at 1 kHz
PHYS_SUBSTEPS = 2    # physics at 2 kHz, torque held between control ticks

# FR3 limits from the Franka FCI docs. Exceeding them triggers a reflex.
FR3_DQ_MAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
FR3_TAU_MAX = np.array([87, 87, 87, 87, 12, 12, 12], dtype=float)
FR3_V_MAX = 3.0      # m/s, Cartesian translation
FR3_W_MAX = 2.5      # rad/s, Cartesian rotation

# crisp_controllers src/cartesian_controller.yaml defaults (upstream 0279dc8).
CRISP_DEFAULTS = {
    "task.k_pos_x": 500.0, "task.k_pos_y": 500.0, "task.k_pos_z": 500.0,
    "task.k_rot_x": 30.0, "task.k_rot_y": 30.0, "task.k_rot_z": 30.0,
    "task.d_pos_x": -1.0, "task.d_pos_y": -1.0, "task.d_pos_z": -1.0,
    "task.d_rot_x": -1.0, "task.d_rot_y": -1.0, "task.d_rot_z": -1.0,
    "task.error_clip.x": 0.1, "task.error_clip.y": 0.1, "task.error_clip.z": 0.1,
    "task.error_clip.rx": 0.5, "task.error_clip.ry": 0.5, "task.error_clip.rz": 0.5,
    "nullspace.stiffness": 1.0,
    "nullspace.damping": -1.0,
    "nullspace.regularization": 1e-6,
    "nullspace.projector_type": "kinematic",
    "nullspace.max_tau": 5.0,
    **{f"nullspace.weights.{j}.value": 1.0 for j in JOINTS},
    "use_operational_space": False,
    "operational_space_regularization": 0.01,
    "variable_max_stiffness.translational": 900.0,
    "variable_max_stiffness.rotational": 60.0,
    "filter.target_pose": 0.1,
    "filter.q": 0.5,
    "filter.dq": 0.5,
    "filter.q_ref": 0.5,
    "filter.output_torque": 0.5,
    "use_friction": False,
    "use_coriolis_compensation": False,
    "use_gravity_compensation": False,
    "use_local_jacobian": False,
    "limit_error": True,
    "limit_torques": True,
    "joint_limit_repulsion.enabled": True,
    "joint_limit_repulsion.safe_range": 0.1,
    "joint_limit_repulsion.max_torque": 5.0,
    "max_delta_tau": 0.5,
    "stop_commands": False,
    "friction.fp1": [0.54615, 0.87224, 0.64068, 1.2794, 0.83904, 0.30301, 0.56489],
    "friction.fp2": [5.1181, 9.0657, 10.136, 5.5903, 8.3469, 17.133, 10.336],
    "friction.fp3": [0.039533, 0.025882, -0.04607, 0.036194, 0.026226, -0.021047, 0.0035526],
}
# Keys that matter on the robot but not here.
IGNORED_KEYS = {"use_sim_time", "end_effector_frame", "joints"}


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------
def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def load_config(path: Path, overrides: list[str]) -> dict:
    raw = yaml.safe_load(path.read_text()) or {}
    # Accept both the flat "task.k_pos_x" style used in this repo and the
    # nested ros2 param style (controller: ros__parameters: task: ...).
    flat = _flatten(raw)
    flat = {k.split("ros__parameters.", 1)[-1]: v for k, v in flat.items()}
    for ov in overrides:
        k, _, v = ov.partition("=")
        flat[k.strip()] = yaml.safe_load(v)
    cfg = dict(CRISP_DEFAULTS)
    for k, v in flat.items():
        if k in CRISP_DEFAULTS:
            cfg[k] = v
        elif k not in IGNORED_KEYS:
            print(f"  [{path.name}] note: '{k}' is not simulated, ignored")
    return cfg


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def build_model(mjcf: Path, payload_mass: float, payload_com: float, tcp: float,
                plant_friction: str) -> mujoco.MjModel:
    xml = mjcf.read_text()
    xml = xml.replace('meshdir="assets"', f'meshdir="{mjcf.parent / "assets"}"')
    # Tool stack as one cylinder body on the flange; inertia from
    # set_franka_load.sh (r = 40 mm, h = 210 mm).
    payload = f"""
                      <body name="payload" pos="0 0 0.107">
                        <inertial pos="0 0 {payload_com}" mass="{max(payload_mass, 1e-6)}"
                          diaginertia="0.00527 0.00527 0.00104"/>
                        <geom type="cylinder" size="0.04 0.105" pos="0 0 0.105"
                          rgba="0.25 0.25 0.3 1" contype="0" conaffinity="0"/>
                        <site name="flange" pos="0 0 0" size="0.006" rgba="1 0.5 0 1"/>
                        <site name="ee" pos="0 0 {tcp}" size="0.006" rgba="0 0.6 1 1"/>
                      </body>"""
    xml = xml.replace('<site name="attachment_site" pos="0 0 0.107"/>',
                      '<site name="attachment_site" pos="0 0 0.107"/>' + payload)
    scene = """
    <visual><global offwidth="1280" offheight="720"/><scale forcewidth="0.02"/></visual>
    <worldbody>
      <light pos="0 0 3" dir="0 0 -1" directional="true"/>
      <geom name="floor" type="plane" size="2 2 0.05" rgba="0.85 0.85 0.85 1"
        contype="0" conaffinity="0"/>"""
    xml = xml.replace("<worldbody>", scene, 1)
    # Gravity compensation must exist at compile time: MuJoCo skips it when
    # the compiled model has no gravcomp body, whatever body_gravcomp says later.
    xml = xml.replace("<body ", '<body gravcomp="1" ')
    m = mujoco.MjModel.from_xml_string(xml)

    # The menagerie position servos would hold the arm; zero them so only our
    # torques act (CRISP drives the effort interface).
    m.actuator_gainprm[:] = 0
    m.actuator_biasprm[:] = 0
    if plant_friction != "menagerie":
        m.dof_damping[:] = 0
        m.dof_frictionloss[:] = 0
    m.opt.timestep = CTRL_DT / PHYS_SUBSTEPS
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    return m


def set_gravcomp(m: mujoco.MjModel, payload_mass: float, declared_load: float):
    """The Franka cancels gravity from its own link model plus the declared load."""
    m.body_gravcomp[:] = 1.0
    pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "payload")
    m.body_gravcomp[pid] = declared_load / payload_mass if payload_mass > 0 else 0.0


# --------------------------------------------------------------------------
# CRISP CartesianController port
# --------------------------------------------------------------------------
def ema(output, current, alpha):
    """crisp utils/fiters.hpp: (1 - alpha) * current + alpha * output."""
    return (1.0 - alpha) * current + alpha * output


def damped_pinv(A: np.ndarray, eps: float) -> np.ndarray:
    """crisp utils/pseudo_inverse.hpp pseudo_inverse (damped)."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return Vt.T @ np.diag(s / (s * s + eps * eps)) @ U.T


def crisp_friction(dq, fp1, fp2, fp3):
    return fp1 / (1 + np.exp(-fp2 * (dq + fp3))) - fp1 / (1 + np.exp(-fp2 * fp3))


def log3(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    if q[0] < 0:
        q = -q
    v = q[1:]
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.zeros(3)
    return 2.0 * math.atan2(n, q[0]) * v / n


class CrispCartesian:
    def __init__(self, m: mujoco.MjModel, cfg: dict):
        self.m, self.cfg = m, cfg
        self.d = mujoco.MjData(m)  # the controller's own model evaluation
        self.ee = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee")
        self.lo = m.jnt_range[:NJ, 0].copy()
        self.hi = m.jnt_range[:NJ, 1].copy()
        self.fp = [np.asarray(cfg[f"friction.fp{i}"], float) for i in (1, 2, 3)]
        self._set_gains()

    def _set_gains(self):
        c = self.cfg
        k = np.array([c[f"task.k_{a}"] for a in
                      ("pos_x", "pos_y", "pos_z", "rot_x", "rot_y", "rot_z")], float)
        k[:3] = np.clip(k[:3], 0, c["variable_max_stiffness.translational"])
        k[3:] = np.clip(k[3:], 0, c["variable_max_stiffness.rotational"])
        draw = np.array([c[f"task.d_{a}"] for a in
                         ("pos_x", "pos_y", "pos_z", "rot_x", "rot_y", "rot_z")], float)
        raw_k = np.array([c[f"task.k_{a}"] for a in
                          ("pos_x", "pos_y", "pos_z", "rot_x", "rot_y", "rot_z")], float)
        # Upstream uses the UNCLAMPED param k for the automatic damping.
        dmp = np.where(draw > 0, draw, 2.0 * np.sqrt(np.maximum(raw_k, 0)))
        self.K, self.D = np.diag(k), np.diag(dmp)
        w = np.array([c[f"nullspace.weights.{j}.value"] for j in JOINTS], float)
        self.Kns = np.diag(c["nullspace.stiffness"] * w)
        if c["nullspace.damping"] > 0:
            self.Dns = np.diag(c["nullspace.damping"] * w)
        else:
            self.Dns = np.diag(2.0 * np.sqrt(np.diag(self.Kns)))
        self.clip = np.array([c[f"task.error_clip.{a}"] for a in
                              ("x", "y", "z", "rx", "ry", "rz")], float)

    def activate(self, q_meas, dq_meas):
        """on_activate: filters start at the measurement, target = current pose."""
        self.q, self.dq = q_meas.copy(), dq_meas.copy()
        self.q_ref, self.q_target = q_meas.copy(), q_meas.copy()
        self.tau_prev = np.zeros(NJ)
        self._fk()
        self.p_target = self.d.site_xpos[self.ee].copy()
        self.R_target = self.d.site_xmat[self.ee].reshape(3, 3).copy()
        self.p_des, self.R_des = self.p_target.copy(), self.R_target.copy()

    def _fk(self):
        self.d.qpos[:NJ], self.d.qvel[:NJ] = self.q, self.dq
        mujoco.mj_forward(self.m, self.d)

    def update(self, q_meas, dq_meas) -> dict:
        c, m, d = self.cfg, self.m, self.d
        self.q_ref = ema(self.q_ref, self.q_target, c["filter.q_ref"])
        self.q = ema(self.q, q_meas, c["filter.q"])
        self.dq = ema(self.dq, dq_meas, c["filter.dq"])
        self._fk()

        a = c["filter.target_pose"]
        self.p_des = ema(self.p_des, self.p_target, a)
        # target fixed at the activation pose, so the slerp is the identity
        p = d.site_xpos[self.ee]
        R = d.site_xmat[self.ee].reshape(3, 3)

        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.ee)
        jp, jr = jp[:, :NJ], jr[:, :NJ]
        if c["use_local_jacobian"]:
            err = np.r_[R.T @ (self.p_des - p), log3(R.T @ self.R_des)]
            J = np.vstack([R.T @ jp, R.T @ jr])
        else:
            err = np.r_[self.p_des - p, log3(self.R_des @ R.T)]
            J = np.vstack([jp, jr])
        if c["limit_error"]:
            err = np.clip(err, -self.clip, self.clip)

        need_M = c["nullspace.projector_type"] == "dynamic" or c["use_operational_space"]
        if need_M:
            M = np.zeros((m.nv, m.nv))
            mujoco.mj_fullM(m, M, d.qM)
            Minv = np.linalg.inv(M[:NJ, :NJ])
            Mx = damped_pinv(J @ Minv @ J.T, c["operational_space_regularization"])
        pt = c["nullspace.projector_type"]
        if pt == "dynamic":
            Jbar = Minv @ J.T @ Mx
            N = np.eye(NJ) - J.T @ Jbar.T
        elif pt == "kinematic":
            N = np.eye(NJ) - damped_pinv(J, c["nullspace.regularization"]) @ J
        elif pt == "none":
            N = np.eye(NJ)
        else:
            raise ValueError(f"unknown nullspace.projector_type {pt}")

        f_task = self.K @ err - self.D @ (J @ self.dq)
        tau_task = J.T @ (Mx @ f_task if c["use_operational_space"] else f_task)

        sr, mt = c["joint_limit_repulsion.safe_range"], c["joint_limit_repulsion.max_torque"]
        lo_r = np.clip((sr - (self.q - self.lo)) / sr, 0, 1)
        hi_r = np.clip((sr - (self.hi - self.q)) / sr, 0, 1)
        tau_jl = np.where(self.q - self.lo < sr, mt * lo_r, 0) - \
            np.where(self.hi - self.q < sr, mt * hi_r, 0)

        tau_sec = self.Kns @ (self.q_ref - self.q) + self.Dns @ (0.0 - self.dq)
        mx = c["nullspace.max_tau"]
        tau_ns = np.clip(N @ tau_sec, -mx, mx)

        tau_fr = crisp_friction(self.dq, *self.fp) if c["use_friction"] else np.zeros(NJ)

        tau_cor, tau_g = np.zeros(NJ), np.zeros(NJ)
        if c["use_coriolis_compensation"] or c["use_gravity_compensation"]:
            full = np.zeros(m.nv)
            mujoco.mj_rne(m, d, 0, full)           # C(q,dq)dq + g(q)
            d.qvel[:] = 0
            grav = np.zeros(m.nv)
            mujoco.mj_rne(m, d, 0, grav)           # g(q)
            d.qvel[:NJ] = self.dq
            if c["use_coriolis_compensation"]:
                tau_cor = (full - grav)[:NJ]
            if c["use_gravity_compensation"]:
                tau_g = grav[:NJ]

        tau_d = tau_task + tau_ns + tau_fr + tau_cor + tau_g + tau_jl
        if c["limit_torques"]:
            tau_d = self.tau_prev + np.clip(tau_d - self.tau_prev,
                                            -c["max_delta_tau"], c["max_delta_tau"])
        tau_d = ema(tau_d, self.tau_prev, c["filter.output_torque"])
        self.tau_prev = tau_d
        if c["stop_commands"]:
            tau_d = np.zeros(NJ)
        return dict(tau=tau_d, tau_task=tau_task, tau_ns=tau_ns, err=err)


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------
def parse_dir(s: str) -> np.ndarray:
    named = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}
    s = s.strip().lower()
    if s.lstrip("+-") in named:
        v = np.array(named[s.lstrip("+-")], float) * (-1 if s.startswith("-") else 1)
    else:
        v = np.array([float(t) for t in s.split(",")])
    n = np.linalg.norm(v)
    if v.shape != (3,) or n == 0:
        raise SystemExit(f"bad direction '{s}': use x, -z or e.g. 1,0,1")
    return v / n


def pulse(t, t0, dur, ramp):
    """Force envelope in [0, 1]: optional cosine ramp up/down."""
    if t < t0 or t > t0 + dur:
        return 0.0
    if ramp <= 0:
        return 1.0
    r = min(ramp, dur / 2)
    u = min(t - t0, t0 + dur - t)
    return 1.0 if u >= r else 0.5 - 0.5 * math.cos(math.pi * u / r)


class Sim:
    def __init__(self, m, cfg, args, q0):
        self.m, self.args = m, args
        self.d = mujoco.MjData(m)
        self.ctl = CrispCartesian(m, cfg)
        self.reset(q0)
        self.flange = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "flange")
        self.ee = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee")
        self.payload = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "payload")
        self.fp = [np.asarray(CRISP_DEFAULTS[f"friction.fp{i}"], float) for i in (1, 2, 3)]
        self.rng = np.random.default_rng(0)
        self.out = {}

    def reset(self, q0):
        """Arm at rest at q0, controller (re)activated there. Keeps the MjData object."""
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:NJ] = q0
        mujoco.mj_forward(self.m, self.d)
        self.ctl.activate(q0.copy(), np.zeros(NJ))
        self.tau = np.zeros(NJ)

    def control_tick(self):
        dq_meas = self.d.qvel[:NJ].copy()
        if self.args.dq_noise > 0:
            dq_meas += self.rng.normal(0, self.args.dq_noise, NJ)
        self.out = self.ctl.update(self.d.qpos[:NJ].copy(), dq_meas)
        self.tau = np.clip(self.out["tau"], -FR3_TAU_MAX, FR3_TAU_MAX)

    def phys_step(self, f_world, t_world):
        d = self.d
        d.qfrc_applied[:] = 0
        d.qfrc_applied[:NJ] = self.tau
        if self.args.plant_friction == "crisp":
            d.qfrc_applied[:NJ] -= crisp_friction(d.qvel[:NJ], *self.fp)
        if np.any(f_world) or np.any(t_world):
            mujoco.mj_applyFT(self.m, d, f_world, t_world, d.site_xpos[self.flange].copy(),
                              self.payload, d.qfrc_applied)
        mujoco.mj_step(self.m, d)


def run(m, cfg, args, q0, fdir, tdir) -> dict:
    sim = Sim(m, cfg, args, q0)
    d = sim.d
    n = int(round(args.t_total / CTRL_DT))
    p0 = d.site_xpos[sim.ee].copy()
    R0 = d.site_xmat[sim.ee].reshape(3, 3).copy()
    log = {k: [] for k in ("t", "q", "p", "rot", "v", "w", "tau", "f", "tq", "tau_ns")}
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for i in range(n):
        t = i * CTRL_DT
        sim.control_tick()
        env = pulse(t, args.t_start, args.duration, args.ramp)
        R = d.site_xmat[sim.flange].reshape(3, 3)
        f = env * args.force * (R @ fdir if args.frame == "ee" else fdir)
        tq = env * args.torque * (R @ tdir if args.frame == "ee" else tdir)
        for _ in range(PHYS_SUBSTEPS):
            sim.phys_step(f, tq)
        mujoco.mj_jacSite(m, d, jp, jr, sim.ee)
        log["t"].append(t + CTRL_DT)
        log["q"].append(d.qpos[:NJ].copy())
        log["p"].append(d.site_xpos[sim.ee] - p0)
        log["rot"].append(log3(d.site_xmat[sim.ee].reshape(3, 3) @ R0.T))
        log["v"].append(jp[:, :NJ] @ d.qvel[:NJ])
        log["w"].append(jr[:, :NJ] @ d.qvel[:NJ])
        log["tau"].append(sim.tau.copy())
        log["tau_ns"].append(sim.out["tau_ns"].copy())
        log["f"].append(f.copy())
        log["tq"].append(tq.copy())
        if not np.all(np.isfinite(d.qpos)):
            print("  simulation diverged (NaN) - unstable gains?")
            break
    L = {k: np.array(v) for k, v in log.items()}
    L["q0"] = q0
    return L


def apparent_mass(m, q0, fdir) -> float:
    """Mass felt at the EE along fdir when every other direction is free."""
    d = mujoco.MjData(m)
    d.qpos[:NJ] = q0
    mujoco.mj_forward(m, d)
    ee = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "flange")
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jp, jr, ee)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, M, d.qM)
    Jp = jp[:, :NJ]
    return 1.0 / float(fdir @ Jp @ np.linalg.inv(M[:NJ, :NJ]) @ Jp.T @ fdir)


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------
def summarize(name, L, args, fdir) -> list[str]:
    t, p, v = L["t"], L["p"], L["v"]
    t_end = args.t_start + args.duration
    i_end = min(np.searchsorted(t, t_end), len(t) - 1)
    along = p @ fdir
    speed = np.linalg.norm(v, axis=1)
    wspeed = np.linalg.norm(L["w"], axis=1)
    dq = np.gradient(L["q"], t, axis=0)
    after = speed[i_end:]
    moving = np.nonzero(after > 0.005)[0]
    stop_t = (moving[-1] + 1) * CTRL_DT if len(moving) else 0.0
    still_moving = len(moving) and moving[-1] >= len(after) - 2

    warn = []
    if speed.max() > FR3_V_MAX:
        warn.append(f"EE speed {speed.max():.2f} > {FR3_V_MAX} m/s")
    if wspeed.max() > FR3_W_MAX:
        warn.append(f"EE rot speed {wspeed.max():.2f} > {FR3_W_MAX} rad/s")
    over = np.abs(dq).max(axis=0) > FR3_DQ_MAX
    if over.any():
        warn.append("joint speed limit: J" + ",".join(str(i + 1) for i in np.nonzero(over)[0]))
    tau_hit = np.abs(L["tau"]).max(axis=0) >= FR3_TAU_MAX - 1e-6
    if tau_hit.any():
        warn.append("torque saturated: J" + ",".join(str(i + 1) for i in np.nonzero(tau_hit)[0]))
    return [
        name,
        f"{1000 * along[i_end]:8.1f}",
        f"{1000 * along[-1]:8.1f}",
        f"{1000 * (along[-1] - along[i_end]):8.1f}",
        f"{1000 * np.linalg.norm(p[-1] - fdir * along[-1]):8.1f}",
        f"{speed.max():6.3f}",
        f"{np.degrees(np.linalg.norm(L['rot'][-1])):6.1f}",
        (">" if still_moving else "") + f"{stop_t:5.2f}",
        f"{np.degrees(np.linalg.norm(L['q'][-1] - L['q0'])):6.1f}",
        "; ".join(warn) or "-",
    ]


def print_table(rows):
    head = ["config", "push mm", "final mm", "coast mm", "off-ax mm", "vmax", "rot deg",
            "stop s", "q drift", "Franka reflex risk"]
    w = [max(len(str(r[i])) for r in rows + [head]) for i in range(len(head))]
    fmt = "  ".join(f"{{:<{x}}}" if i in (0, 9) else f"{{:>{x}}}" for i, x in enumerate(w))
    print(fmt.format(*head))
    for r in rows:
        print(fmt.format(*r))
    print("  push/final mm: EE displacement along the push at release / at the end;"
          " coast: travel after release;\n  off-ax: drift off the push axis; vmax m/s;"
          " stop s: time after release until < 5 mm/s ('>' = still moving);"
          "\n  q drift: total joint-space change (deg), i.e. how much the elbow wandered.")


def plot(results, args, fdir, out_png: Path, show: bool):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    ax = ax.ravel()
    for name, L in results:
        t = L["t"]
        ax[1].plot(t, 1000 * L["p"] @ fdir, label=name)
        ax[2].plot(t, np.linalg.norm(L["v"], axis=1), label=name)
        ax[3].plot(t, np.degrees(np.linalg.norm(L["rot"], axis=1)), label=name)
        ax[4].plot(t, np.degrees(np.linalg.norm(L["q"] - L["q0"], axis=1)), label=name)
        ax[5].plot(1000 * L["p"][:, 0], 1000 * L["p"][:, 2], label=name)
    L = results[0][1]
    ax[0].plot(L["t"], L["f"] @ fdir, "k", label="force along push (N)")
    if args.torque:
        ax[0].plot(L["t"], np.linalg.norm(L["tq"], axis=1), "k--", label="|torque| (Nm)")
    ax[0].set(title="applied at the flange", xlabel="s")
    ax[1].set(title="EE displacement along push", xlabel="s", ylabel="mm")
    ax[2].set(title="EE speed", xlabel="s", ylabel="m/s")
    ax[2].axhline(0.005, color="grey", ls=":", lw=0.8)
    ax[3].set(title="EE rotation from start", xlabel="s", ylabel="deg")
    ax[4].set(title="joint-space drift |q - q0| (elbow wander)", xlabel="s", ylabel="deg")
    ax[5].set(title="EE path, side view (x-z)", xlabel="x mm", ylabel="z mm")
    ax[5].set_aspect("equal", adjustable="datalim")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(f"{args.force:g} N along {np.round(fdir, 2).tolist()} ({args.frame} frame)"
                 f" for {args.duration:g} s" + (f", {args.torque:g} Nm torque" if args.torque else "")
                 + f"; payload {args.payload_mass:g} kg, declared {args.declared_load:g} kg")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    print(f"plot: {out_png}")
    if show:
        plt.show()


def _add_geom(scn, gtype, size, pos, rgba, mat=None):
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                        np.eye(3).reshape(-1) if mat is None else mat, np.asarray(rgba, np.float32))
    scn.ngeom += 1
    return g


def _add_arrow(scn, start, vec, rgba):
    g = _add_geom(scn, mujoco.mjtGeom.mjGEOM_ARROW, [0.01, 0.01, 0.1], start, rgba)
    if g is not None:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.01,
                             np.asarray(start, float), np.asarray(start + vec, float))


COLORS = [(0.12, 0.47, 0.71, 1), (1.0, 0.5, 0.05, 1), (0.17, 0.63, 0.17, 1),
          (0.84, 0.15, 0.16, 1), (0.58, 0.4, 0.74, 1)]


def replay(m, results, args):
    import mujoco.viewer
    d = mujoco.MjData(m)
    ee = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee")
    flange = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "flange")
    trails = []
    for _, L in results:
        d.qpos[:NJ] = L["q0"]
        mujoco.mj_forward(m, d)
        trails.append(L["p"] + d.site_xpos[ee])
    step = max(1, int(round(1 / 60 / CTRL_DT / args.replay_speed)))
    print("replay: close the window to finish. Arrow = applied force (10 cm per 10 N);"
          " trails per config:", ", ".join(f"{n} = {c}" for (n, _), c in
                                         zip(results, ["blue", "orange", "green", "red", "purple"])))
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:] = trails[0][0]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.6, 135, -20
        while v.is_running():
            for k, (name, L) in enumerate(results):
                print(f"  playing {name}")
                for i in range(0, len(L["t"]), step):
                    if not v.is_running():
                        return
                    t0 = time.perf_counter()
                    d.qpos[:NJ] = L["q"][i]
                    mujoco.mj_forward(m, d)
                    scn = v.user_scn
                    scn.ngeom = 0
                    for kk in range(k + 1):
                        tr = trails[kk][: i + 1 if kk == k else None: 20]
                        for pt in tr:
                            _add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.004] * 3, pt,
                                      COLORS[kk % len(COLORS)])
                    f = L["f"][i]
                    if np.linalg.norm(f) > 1e-6:
                        _add_arrow(scn, d.site_xpos[flange] - f / 100, f / 100, (1, 0.1, 0.1, 1))
                    v.sync()
                    time.sleep(max(0.0, step * CTRL_DT / args.replay_speed
                                   - (time.perf_counter() - t0)))
                time.sleep(0.8)


def interactive(m, cfg, args, q0):
    import mujoco.viewer
    keys = {ord("1"): "+x", ord("2"): "-x", ord("3"): "+y", ord("4"): "-y",
            ord("5"): "+z", ord("6"): "-z"}
    state = {"push": None, "t_push": -1.0, "reset": False}

    def on_key(code):
        if code in keys:
            state["push"] = parse_dir(keys[code])
            state["t_push"] = sim_t[0]
            print(f"  push {keys[code]} {args.force:g} N for {args.duration:g} s")
        elif code == ord("R"):
            state["reset"] = True

    sim_t = [0.0]
    sim = Sim(m, cfg, args, q0)
    print("interactive: keys 1-6 push +x -x +y -y +z -z (world), R resets to home,\n"
          "  ctrl + right-drag on a link applies a mouse force (viewer perturbation).")
    with mujoco.viewer.launch_passive(m, sim.d, key_callback=on_key) as v:
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.6, 135, -20
        wall0 = time.perf_counter()
        while v.is_running():
            if state["reset"]:
                sim.reset(q0)
                state.update(reset=False, push=None)
                print("  reset to home")
            target = time.perf_counter() - wall0
            n = 0
            f = np.zeros(3)
            while sim_t[0] < target and n < 50:
                f = np.zeros(3)
                if state["push"] is not None:
                    env = pulse(sim_t[0], state["t_push"], args.duration, args.ramp)
                    f = env * args.force * state["push"]
                sim.control_tick()
                for _ in range(PHYS_SUBSTEPS):
                    sim.phys_step(f, np.zeros(3))
                sim_t[0] += CTRL_DT
                n += 1
            if sim_t[0] < target - 0.1:          # can't keep up: don't spiral
                wall0 += target - sim_t[0]
            scn = v.user_scn
            scn.ngeom = 0
            if np.linalg.norm(f) > 1e-6:
                fl = sim.d.site_xpos[sim.flange]
                _add_arrow(scn, fl - f / 100, f / 100, (1, 0.1, 0.1, 1))
            v.sync()
            time.sleep(0.002)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n\n".join(__doc__.split("\n\n")[1:3]))
    ap.add_argument("configs", nargs="*", type=Path,
                    default=[REPO / "config/control/fci_programming.yaml"],
                    help="CRISP controller YAML(s); several are overlaid for comparison")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
                    help="override a parameter in every config, e.g. task.d_pos_x=20")
    g = ap.add_argument_group("push")
    g.add_argument("--force", type=float, default=10.0, help="N (default 10)")
    g.add_argument("--duration", type=float, default=0.5, help="s the force is held (default 0.5)")
    g.add_argument("--direction", default="x", help="x, -z, or 1,0,1 (default x)")
    g.add_argument("--torque", type=float, default=0.0, help="Nm about --torque-direction")
    g.add_argument("--torque-direction", default="z")
    g.add_argument("--frame", choices=["world", "ee"], default="world",
                   help="world: fixed direction; ee: direction turns with the flange")
    g.add_argument("--ramp", type=float, default=0.05,
                   help="s of cosine ramp at each end, like a hand (0 = square pulse)")
    g.add_argument("--t-start", type=float, default=0.2)
    g.add_argument("--t-total", type=float, default=3.0, help="s simulated (default 3)")
    g = ap.add_argument_group("robot")
    g.add_argument("--q0", default="home",
                   help="'home', a pose number from home_pose.yaml, or 7 comma-separated rad")
    g.add_argument("--payload-mass", type=float, default=1.3, help="kg actually on the flange")
    g.add_argument("--payload-com", type=float, default=0.0855, help="m past the flange")
    g.add_argument("--declared-load", type=float, default=None,
                   help="kg the Franka was told (default = --payload-mass, i.e. correct)")
    g.add_argument("--tcp", type=float, default=0.1034,
                   help="m from flange to the controller's end_effector_frame")
    g.add_argument("--plant-friction", choices=["crisp", "menagerie", "none"], default="crisp",
                   help="true joint friction: CRISP's model (use_friction cancels it), "
                        "the menagerie values, or none")
    g.add_argument("--dq-noise", type=float, default=0.0, help="rad/s std added to measured dq")
    g.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    g = ap.add_argument_group("output")
    g.add_argument("--viewer", action="store_true", help="replay in the MuJoCo viewer")
    g.add_argument("--replay-speed", type=float, default=1.0, help="0.25 = slow motion")
    g.add_argument("--interactive", action="store_true",
                   help="live sim of the FIRST config; push with keys or the mouse")
    g.add_argument("--show", action="store_true", help="open the plot window")
    g.add_argument("--out", type=Path, default=REPO / "logs/sim_impedance/push.png")
    args = ap.parse_args()
    if args.declared_load is None:
        args.declared_load = args.payload_mass

    if not args.mjcf.exists():
        sys.exit(f"FR3 model not found at {args.mjcf}. Get it with\n"
                 "  python -c \"from robot_descriptions import fr3_mj_description\"\n"
                 "or pass --mjcf path/to/mujoco_menagerie/franka_fr3/fr3.xml")
    home = yaml.safe_load(HOME_POSE.read_text())
    if args.q0 == "home":
        q0 = np.array(home["home_config"], float)
    elif args.q0.isdigit():
        q0 = np.array(home["poses"][int(args.q0)], float)
    else:
        q0 = np.array([float(x) for x in args.q0.split(",")])

    m = build_model(args.mjcf, args.payload_mass, args.payload_com, args.tcp,
                    args.plant_friction)
    set_gravcomp(m, args.payload_mass, args.declared_load)
    fdir = parse_dir(args.direction)
    tdir = parse_dir(args.torque_direction)

    cfgs = []
    for path in args.configs:
        path = path if path.is_absolute() else (Path.cwd() / path)
        cfgs.append((path.stem, load_config(path, args.set)))

    if args.interactive:
        interactive(m, cfgs[0][1], args, q0)
        return

    lam = apparent_mass(m, q0, fdir)
    print(f"\napparent mass at the flange along the push: {lam:.2f} kg")
    results, rows = [], []
    for name, cfg in cfgs:
        c = CrispCartesian(m, cfg)
        dd = np.diag(c.D)
        hint = ""
        if np.abs(fdir) @ np.diag(c.K)[:3] == 0 and dd[:3] @ np.abs(fdir) > 0:
            dlin = float(np.abs(fdir) @ dd[:3])
            hint = (f"  (free-drive, rough 1-D estimate: v_terminal ~ F/D = "
                    f"{args.force / dlin:.2f} m/s, time const ~ m/D = {lam / dlin:.2f} s)")
        print(f"{name}: K = {np.round(np.diag(c.K), 1).tolist()}  "
              f"D = {np.round(dd, 2).tolist()}  nullspace K/D = "
              f"{c.Kns[0, 0]:g}/{c.Dns[0, 0]:.2f}{hint}")
        t0 = time.perf_counter()
        L = run(m, cfg, args, q0, fdir, tdir)
        print(f"  simulated {args.t_total:g} s in {time.perf_counter() - t0:.1f} s")
        results.append((name, L))
        rows.append(summarize(name, L, args, fdir))
    print()
    print_table(rows)
    plot(results, args, fdir, args.out, args.show)
    if args.viewer:
        replay(m, results, args)


if __name__ == "__main__":
    main()
