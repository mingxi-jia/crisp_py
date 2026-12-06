"""Remove the robot from the side cameras' depth (deploy_sphere --mask-robot).

A depth pixel is lifted to a 3D point in the robot base; if that point lies
inside the robot, or within a margin of its surface, the pixel's depth is set
to 0, which the policy treats as "no point here". The test is made in 3D, not
in the image, so something behind or in front of the arm along the same line
of sight is kept.

Where the robot is comes from the measured joint angles and gripper reading:

    fr3_link0 .. fr3_link7   the URDF's collision meshes, posed by FK over
                             control/fr3_robot.urdf
    tool_mount               the FT 300 sensor + coupling, as a cylinder from the
                             flange to the gripper's base
    gripper_palm             Robotiq 2F-85 base (MuJoCo menagerie meshes)
    gripper_fingers          the 2F-85 linkage at the measured opening (the
                             linkage solved in MuJoCo for 9 openings when the
                             model file is built; the nearest one is used)
    wrist_camera             a box around the in-hand camera, placed by its
                             calibration

NOT TRAINED ON by most checkpoints. The pod policies were prepped with
robot_mask: none -- the arm is in every training cloud -- so for them this
takes the input away from what the checkpoint saw.

The candy "rmask" checkpoints WERE trained on masked depth, with a different
robot model and margin (DUO's sampled points, 4 cm, fingers kept). A config
with a `robot_mask:` block gets that mask (TrainedRobotPoints below) on every
request without any flag; the model described above is not used for them.

What it does not do
    - An object held between the fingers is within the margin of the pads, so
      it goes with them. keep_fingers leaves the finger linkage (and what it
      holds) in the cloud and removes the rest.
    - Depth pixels that straddle the arm's outline (stereo smears the edge
      between arm and background) land off the surface by more than the margin
      and stay, as a thin halo.
    - Cables, and the bracket of the wrist camera beyond its box.

The geometry is precomputed into config/robot_mask_model.npz (signed distance
on a 4 mm grid per body), so a rollout needs only numpy. Rebuild it after a
change of gripper or tool stack; that needs the meshes, open3d and mujoco:

    python -m deploy.sphere.robot_mask --build
    python -m deploy.deploy_sphere --config ... --mask-robot --check-geometry   # writes robot_mask_<cam>.png
"""

from __future__ import annotations

import argparse
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MODEL_FILE = REPO / "config" / "robot_mask_model.npz"
FRANKA_DESCRIPTION = "~/ros2_ws/install/franka_description/share/franka_description"   # package://franka_description
ROBOTIQ_MJCF = "~/mingxi_ws/crisp/gello_software/third_party/mujoco_menagerie/robotiq_2f85/2f85.xml"

FLANGE = "fr3_link8"
VOXEL = 0.004               # [m]
PAD = 0.06                  # grid reach beyond each body's bounds = the largest usable margin [m]
N_OPENINGS = 9              # gripper linkage samples, fully open .. fully closed
TOOL_MOUNT_RADIUS = 0.0375  # FT 300 body [m]
# The 2F-85 about the flange's z, relative to the menagerie model's own frame.
# Checked on the side views (--check-geometry): the fingers must lie on the fingers.
GRIPPER_YAW = np.pi / 2
# The in-hand camera's body in its optical frame (x right, y down, z forward) [m]: lo, hi.
WRIST_CAMERA_BOX = ((-0.055, -0.03, -0.045), (0.055, 0.03, 0.01))


def _rigid(R=None, t=(0, 0, 0)) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = t
    return T


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# ---------------------------------------------------------------- kinematics
class ArmLinks:
    """Pose of every link from the base to the flange, by FK over the URDF."""

    def __init__(self, urdf=None):
        from control.projection import DEFAULT_URDF, Chain

        urdf = urdf or DEFAULT_URDF
        self.chain = Chain.from_urdf(urdf, tip=FLANGE)
        child = {j.get("name"): j.find("child").get("link")          # type: ignore[union-attr]
                 for j in ET.parse(urdf).getroot().findall("joint")}
        self.names = [child[j.name] for j in self.chain.joints]

    def poses(self, q) -> dict:
        """{link: 4x4 in the base frame}."""
        from scipy.spatial.transform import Rotation

        q = np.asarray(q, dtype=np.float64).ravel()
        if q.size < self.chain.n_joints:
            raise ValueError(f"need {self.chain.n_joints} joint angles, got {q.size}")
        out, T, i = {}, np.eye(4), 0
        for name, j in zip(self.names, self.chain.joints):
            T = T @ j.origin
            if j.kind in ("revolute", "continuous"):
                T = T @ _rigid(Rotation.from_rotvec(j.axis * q[i]).as_matrix())
                i += 1
            out[name] = T
        return out


def flange_T_tcp(urdf=None) -> np.ndarray:
    """fr3_hand_tcp in the flange frame (constant)."""
    from control.projection import DEFAULT_URDF, Chain

    return Chain.from_urdf(urdf or DEFAULT_URDF, base=FLANGE).fk(np.zeros(0))


# ---------------------------------------------------------------- the model
class Body:
    """Signed distance to one rigid body on a grid in the body's own frame."""

    def __init__(self, sdf: np.ndarray, origin: np.ndarray, voxel: float):
        self.sdf, self.origin, self.voxel = sdf, np.asarray(origin, np.float64), float(voxel)
        size = np.array(sdf.shape) * self.voxel
        self.centre = self.origin + size / 2
        self.radius = float(np.linalg.norm(size) / 2)

    def near(self, P_base: np.ndarray, T: np.ndarray, margin: float) -> np.ndarray:
        """Which points (N, 3, base frame) are within `margin` of the body posed at T."""
        c = T[:3, :3] @ self.centre + T[:3, 3]
        idx = np.flatnonzero(np.einsum("ij,ij->i", P_base - c, P_base - c) < self.radius ** 2)
        out = np.zeros(len(P_base), bool)
        if idx.size == 0:
            return out
        p = (P_base[idx] - T[:3, 3]) @ T[:3, :3]                    # into the body frame
        ijk = np.floor((p - self.origin) / self.voxel).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < self.sdf.shape), axis=1)
        ijk = ijk[ok]
        out[idx[ok]] = self.sdf[ijk[:, 0], ijk[:, 1], ijk[:, 2]] < margin
        return out


class RobotModel:
    """The robot's bodies and where each is for a given joint state."""

    def __init__(self, path=None, urdf=None, T_tcp_cam: np.ndarray | None = None):
        path = Path(path or MODEL_FILE)
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; build it: python -m deploy.sphere.robot_mask --build")
        z = np.load(path, allow_pickle=False)
        self.bodies = {str(n): Body(z[f"{n}/sdf"], z[f"{n}/origin"], float(z["voxel"])) for n in z["names"]}
        self.frames = {str(n): str(f) for n, f in zip(z["names"], z["frames"])}
        self.openings = z["openings"]                       # closed fraction of each finger sample
        self.pad = float(z["pad"])
        self.arm = ArmLinks(urdf)
        # Analytic box for the wrist camera, in the flange frame.
        self.T_flange_cam = None if T_tcp_cam is None else flange_T_tcp(urdf) @ np.asarray(T_tcp_cam, np.float64)

    def finger_bodies(self, closed: float | None) -> list[str]:
        """The finger sample for this gripper reading (1 = closed); every sample when it is unknown."""
        names = [f"gripper_fingers_{i}" for i in range(len(self.openings))]
        if closed is None or not np.isfinite(closed):
            return names
        return [names[int(np.argmin(np.abs(self.openings - float(np.clip(closed, 0, 1)))))]]

    def near(self, P_base, q, closed=None, margin: float = 0.015, keep_fingers: bool = False) -> np.ndarray:
        """Which base-frame points (N, 3) belong to the robot."""
        if margin > self.pad:
            raise ValueError(f"margin {margin} m is beyond what the model file covers ({self.pad} m)")
        P_all = np.asarray(P_base, np.float64)
        link = self.arm.poses(q)
        fingers = [] if keep_fingers else self.finger_bodies(closed)
        used = [(b, link[self.frames[n]]) for n, b in self.bodies.items()
                if not n.startswith("gripper_fingers_") or n in fingers]
        # Most of a scene is nowhere near the robot: keep only the points inside
        # the box around every body's bounding sphere before the per-body tests.
        centres = np.array([T[:3, :3] @ b.centre + T[:3, 3] for b, T in used])
        radii = np.array([b.radius for b, _ in used])
        lo, hi = (centres - radii[:, None]).min(0), (centres + radii[:, None]).max(0)
        if self.T_flange_cam is not None:
            T_cam = link[FLANGE] @ self.T_flange_cam
            reach = float(np.abs(WRIST_CAMERA_BOX).max()) * np.sqrt(3) + margin
            lo, hi = np.minimum(lo, T_cam[:3, 3] - reach), np.maximum(hi, T_cam[:3, 3] + reach)
        sel = np.flatnonzero(np.all((P_all > lo) & (P_all < hi), axis=1))
        P = P_all[sel]
        hit = np.zeros(len(P), bool)
        for body, T in used:
            hit |= body.near(P, T, margin)
        if self.T_flange_cam is not None:
            p = (P - T_cam[:3, 3]) @ T_cam[:3, :3]
            b_lo, b_hi = np.array(WRIST_CAMERA_BOX[0]) - margin, np.array(WRIST_CAMERA_BOX[1]) + margin
            hit |= np.all((p > b_lo) & (p < b_hi), axis=1)
        out = np.zeros(len(P_all), bool)
        out[sel] = hit
        return out


class TrainedRobotPoints:
    """The robot as the masked TRAINING shards saw it (egoNPC robot_mask_shard.py, candy "rmask" runs).

    Not the model above: DUO's RobotArmSegmentation -- points sampled on the
    visual meshes of its Panda + FT sensor + camera mount + Robotiq URDF, posed
    by FK from the joints, voxel-downsampled to 5 mm. A depth point within
    `margin` (0.04 m in training) of any of those points is the robot. The
    finger and knuckle links are left out, as in training (keep_fingers), so
    the gripper reading has no effect on the result.
    """

    def __init__(self, robot_filter):
        import sys

        robot_filter = os.path.expanduser(str(robot_filter))
        if not os.path.isfile(os.path.join(robot_filter, "arm_segmentor.py")):
            raise FileNotFoundError(f"robot_mask.robot_filter: no arm_segmentor.py in {robot_filter}")
        if robot_filter not in sys.path:
            sys.path.insert(0, robot_filter)
        import arm_segmentor

        self.seg = arm_segmentor.RobotArmSegmentation(is_simulation=False)
        self.seg._init_pre_samples()
        self.pad = 0.10

    def near(self, P_base, q, closed=None, margin: float = 0.04, keep_fingers: bool = True) -> np.ndarray:
        from scipy.spatial import cKDTree

        q = np.asarray(q, dtype=np.float64).ravel()
        if q.size < 7 or not np.all(np.isfinite(q[:7])):
            raise ValueError(f"the robot mask needs 7 finite joint angles, got {q}")
        grip = 0.0 if closed is None or not np.isfinite(closed) else float(closed)
        rob = self.seg.get_robot_pcd(q[:7], grip, exclude_patterns=["finger", "knuckle"] if keep_fingers else None)
        P_all = np.asarray(P_base, np.float64)
        sel = np.flatnonzero(np.all((P_all > rob.min(0) - margin) & (P_all < rob.max(0) + margin), axis=1))
        out = np.zeros(len(P_all), bool)
        if sel.size:
            out[sel] = cKDTree(rob).query(P_all[sel], distance_upper_bound=margin, workers=-1)[0] < margin
        return out


def from_conf(conf: dict, repo_root) -> "RobotDepthMask":
    """The mask a checkpoint was TRAINED with: the config's `robot_mask:` block."""
    m = conf["robot_mask"]
    if m.get("model") != "duo_points":
        raise ValueError(f"robot_mask.model: {m.get('model')!r} is not known (duo_points)")
    return RobotDepthMask(conf, repo_root, float(m["margin_m"]), bool(m["keep_fingers"]),
                          model=TrainedRobotPoints(m["robot_filter"]))


# ---------------------------------------------------------------- depth images
class RobotDepthMask:
    """Zeroes the robot's pixels in the side cameras' depth of a RobotObs."""

    def __init__(self, conf: dict, repo_root, margin_m: float = 0.015, keep_fingers: bool = False,
                 model: RobotModel | None = None):
        import cv2

        from deploy.sphere import preprocess as pp

        C = pp.load_calib()
        self.margin, self.keep_fingers = float(margin_m), bool(keep_fingers)
        self.model = model or RobotModel(T_tcp_cam=C[conf["wrist_camera"]["calibration"]]["E"])
        self.cams = {}
        for c in conf["side_cameras"]:
            cal = C[c["calibration"]]
            uu, vv = np.meshgrid(np.arange(cal["w"], dtype=np.float64), np.arange(cal["h"], dtype=np.float64))
            px = np.stack([uu.ravel(), vv.ravel()], -1).reshape(-1, 1, 2)
            xy = cv2.undistortPoints(px, cal["K"], cal["d"]).reshape(-1, 2)      # the raw frame is distorted
            rays = np.concatenate([xy, np.ones((len(xy), 1))], 1)
            self.cams[c["name"]] = (rays, cal["E"], (cal["h"], cal["w"]))
        self.last = {}          # camera -> fraction of its valid depth pixels removed, at the last call

    def mask(self, name: str, depth_mm: np.ndarray, q, closed=None) -> np.ndarray:
        """Bool HxW: the depth pixels of camera `name` that are on the robot."""
        rays, E, shape = self.cams[name]
        if depth_mm.shape != shape:
            raise ValueError(f"{name} depth is {depth_mm.shape[1]}x{depth_mm.shape[0]}, "
                             f"the calibration is {shape[1]}x{shape[0]}")
        z = depth_mm.reshape(-1).astype(np.float64) / 1000.0
        valid = np.flatnonzero(z > 0)
        P = (rays[valid] * z[valid, None]) @ E[:3, :3].T + E[:3, 3]
        out = np.zeros(z.shape, bool)
        out[valid] = self.model.near(P, q, closed, self.margin, self.keep_fingers)
        self.last[name] = float(out.sum() / max(1, valid.size))
        return out.reshape(shape)

    def apply(self, obs):
        """The same obs with the robot's depth removed (a new depth array per camera)."""
        for name in self.cams:
            frame = obs.cameras.get(name)
            if frame is None or frame.depth is None:
                continue
            depth = np.array(frame.depth)
            depth[self.mask(name, depth, obs.joint_values, obs.gripper_value)] = 0
            frame.depth_unmasked = frame.depth      # for the body masks of a vit_drop checkpoint (SpherePolicy.build_request)
            frame.depth = depth
        return obs

    def wrap(self, get_obs):
        return lambda: self.apply(get_obs())

    def describe(self) -> str:
        return (f"robot mask: margin {self.margin * 1000:.0f} mm"
                + (", fingers kept" if self.keep_fingers else "")
                + ("; removed " + ", ".join(f"{n} {f * 100:.0f}%" for n, f in self.last.items()) + " of the depth"
                   if self.last else ""))


# ---------------------------------------------------------------- building the model file
def _sdf_grid(pieces, voxel=VOXEL, pad=PAD):
    """Signed distance (negative inside) to the union of closed meshes [(vertices, faces)], on a grid."""
    import open3d as o3d

    lo = np.min([v.min(0) for v, _ in pieces], 0) - pad
    hi = np.max([v.max(0) for v, _ in pieces], 0) + pad
    shape = np.ceil((hi - lo) / voxel).astype(int)
    axes = [lo[k] + (np.arange(shape[k]) + 0.5) * voxel for k in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    sdf = np.full(len(pts), np.inf, np.float32)
    for v, f in pieces:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(np.asarray(v, np.float32)), o3d.core.Tensor(np.asarray(f, np.uint32)))
        q = o3d.core.Tensor(pts)
        d = scene.compute_distance(q).numpy()
        d[scene.compute_occupancy(q).numpy() > 0.5] *= -1
        sdf = np.minimum(sdf, d)
    return np.clip(sdf, -pad, 2 * pad).reshape(shape).astype(np.float16), lo


def _moved(mesh, T):
    v = np.asarray(mesh.vertices) @ T[:3, :3].T + T[:3, 3]
    return v, np.asarray(mesh.faces)


def _gripper_pieces(mjcf, n=N_OPENINGS):
    """The 2F-85 in its model frame: palm pieces, finger pieces per opening, closed fractions, its length."""
    import mujoco
    import trimesh

    m = mujoco.MjModel.from_xml_path(str(mjcf))
    d = mujoco.MjData(m)
    palm_bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n_) for n_ in ("base_mount", "base")}

    def pieces(want_palm):
        out = []
        for g in range(m.ngeom):
            if (m.geom_bodyid[g] in palm_bodies) != want_palm:
                continue
            T = _rigid(d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g])
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
                mesh = trimesh.Trimesh(v, f, process=False)
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                mesh = trimesh.creation.box(extents=2 * m.geom_size[g])
            else:
                continue
            out.append(_moved(mesh, T))
        return out

    m.opt.gravity[:] = 0
    fingers, closed, length = [], [], 0.0
    drv = m.joint("right_driver_joint")
    for ctrl in np.linspace(0.0, 255.0, n):
        d.ctrl[0] = ctrl
        for _ in range(3000):               # let the actuator and the linkage constraints settle
            mujoco.mj_step(m, d)
        fp = pieces(False)
        fingers.append(fp)
        closed.append(float(d.qpos[drv.qposadr[0]] / drv.range[1]))
        length = max(length, max(v[:, 2].max() for v, _ in fp))
    mujoco.mj_forward(m, d)
    return pieces(True), fingers, np.array(closed), length


def build(out=MODEL_FILE, franka=FRANKA_DESCRIPTION, mjcf=ROBOTIQ_MJCF, urdf=None):
    import trimesh

    from control.kinematics import load_fingertip_offset
    from control.projection import DEFAULT_URDF

    urdf = urdf or DEFAULT_URDF
    franka, mjcf = Path(os.path.expanduser(franka)), Path(os.path.expanduser(mjcf))
    grids, frames = {}, {}

    for link in ET.parse(urdf).getroot().findall("link"):
        name = link.get("name") or ""
        mesh = link.find("collision/geometry/mesh")
        if mesh is None or not name.startswith("fr3_link"):     # fr3_hand is in the URDF but not on this robot
            continue
        if link.find("collision/origin") is not None:
            raise NotImplementedError(f"{name}: a collision <origin> is not handled")
        path = franka / mesh.get("filename").split("franka_description/", 1)[1]
        tm = trimesh.load(path, force="mesh")
        grids[name], frames[name] = _sdf_grid([(np.asarray(tm.vertices), np.asarray(tm.faces))]), name
        print(f"  {name}: {path.name}, grid {grids[name][0].shape}")

    # The tool, in the flange frame. Its length is the one number in
    # config/gripper_geometry.yaml: flange -> fingertip = the TCP joint + the fingertip offset.
    palm, fingers, closed, grip_len = _gripper_pieces(mjcf)
    tool_len = float(flange_T_tcp(urdf)[2, 3] + load_fingertip_offset()[0][2])
    z_grip = tool_len - grip_len
    if not 0.02 < z_grip < 0.09:
        raise RuntimeError(f"tool {tool_len:.4f} m minus the gripper's {grip_len:.4f} m leaves {z_grip:.4f} m "
                           f"for the FT sensor and coupling; expected about 0.05")
    T_grip = _rigid(_rot_z(GRIPPER_YAW), (0, 0, z_grip))
    place = lambda ps: [(v @ T_grip[:3, :3].T + T_grip[:3, 3], f) for v, f in ps]
    cyl = trimesh.creation.cylinder(radius=TOOL_MOUNT_RADIUS, height=z_grip, sections=48)
    grids["tool_mount"] = _sdf_grid([_moved(cyl, _rigid(t=(0, 0, z_grip / 2)))])
    grids["gripper_palm"] = _sdf_grid(place(palm))
    for i, fp in enumerate(fingers):
        grids[f"gripper_fingers_{i}"] = _sdf_grid(place(fp))
    for n in grids:
        frames.setdefault(n, FLANGE)
    print(f"  tool: flange -> fingertip {tool_len * 1000:.1f} mm = sensor + coupling {z_grip * 1000:.1f} mm "
          f"+ gripper {grip_len * 1000:.1f} mm; finger samples at closed = {np.round(closed, 2).tolist()}")

    arrays = {"names": np.array(list(grids)), "frames": np.array([frames[n] for n in grids]),
              "voxel": VOXEL, "pad": PAD, "openings": closed}
    for n, (sdf, origin) in grids.items():
        arrays[f"{n}/sdf"], arrays[f"{n}/origin"] = sdf, origin
    np.savez_compressed(out, **arrays)
    print(f"wrote {out}  ({os.path.getsize(out) / 1e6:.1f} MB, {len(grids)} bodies)")


def overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The removed pixels tinted red on a copy of the colour frame."""
    img = np.ascontiguousarray(rgb).copy()
    img[mask] = (0.45 * img[mask] + 0.55 * np.array([255, 30, 30])).astype(np.uint8)
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="write config/robot_mask_model.npz from the meshes")
    ap.add_argument("--franka-description", default=FRANKA_DESCRIPTION)
    ap.add_argument("--robotiq-mjcf", default=ROBOTIQ_MJCF)
    a = ap.parse_args()
    if not a.build:
        ap.error("nothing to do: pass --build")
    build(franka=a.franka_description, mjcf=a.robotiq_mjcf)
