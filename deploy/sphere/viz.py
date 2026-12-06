"""Drawing helpers for the sphere policy's geometry checks and dry runs.

Everything is projected onto the RAW (distorted, 480x270) side frames with the
calibration's own K and plumb_bob distortion, so a correct calibration puts
the drawn TCP on the physical gripper.
"""

import numpy as np

from deploy.sphere import preprocess as pp


def project(points_base: np.ndarray, calib: dict) -> tuple[np.ndarray, np.ndarray]:
    """Base-frame points (N, 3) -> pixels (N, 2) in the raw frame, and in-front mask."""
    import cv2

    E = calib["E"]                                   # camera -> base
    Einv = np.linalg.inv(E)
    p = np.asarray(points_base, float).reshape(-1, 3)
    pc = p @ Einv[:3, :3].T + Einv[:3, 3]
    front = pc[:, 2] > 0.05
    rvec, _ = cv2.Rodrigues(Einv[:3, :3])
    uv, _ = cv2.projectPoints(p, rvec, Einv[:3, 3], calib["K"], calib["d"])
    return uv.reshape(-1, 2), front


def backproject(depth_m224: np.ndarray, K224: np.ndarray, E: np.ndarray, stride: int = 2) -> np.ndarray:
    """224 depth (m) -> points in E's target frame, pixel centres at u+0.5 as the policy does."""
    vv, uu = np.mgrid[0:pp.SIZE:stride, 0:pp.SIZE:stride]
    z = depth_m224[vv, uu]
    m = z > 0.05
    ray = np.stack([(uu[m] + 0.5 - K224[0, 2]) / K224[0, 0],
                    (vv[m] + 0.5 - K224[1, 2]) / K224[1, 1],
                    np.ones(m.sum())], -1)
    return (ray * z[m][:, None]) @ E[:3, :3].T + E[:3, 3]


def draw_path(rgb: np.ndarray, calib: dict, points_base: np.ndarray, color=(0, 255, 0),
              first_color=(255, 255, 255), radius: int = 3) -> np.ndarray:
    """Polyline of base-frame points on a copy of an RGB frame."""
    import cv2

    img = np.ascontiguousarray(rgb).copy()
    uv, front = project(points_base, calib)
    pts = [tuple(int(round(v)) for v in q) for q, f in zip(uv, front) if f]
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, a, b, color, 1, cv2.LINE_AA)
    for i, q in enumerate(pts):
        cv2.circle(img, q, radius + (1 if i == 0 else 0), first_color if i == 0 else color, -1, cv2.LINE_AA)
    return img


def draw_axes(rgb: np.ndarray, calib: dict, T_base: np.ndarray, length: float = 0.05) -> np.ndarray:
    """A pose's x/y/z axes (red/green/blue) on a copy of an RGB frame."""
    import cv2

    img = np.ascontiguousarray(rgb).copy()
    o = T_base[:3, 3]
    pts = np.stack([o] + [o + T_base[:3, i] * length for i in range(3)])
    uv, front = project(pts, calib)
    if not front.all():
        return img
    o2 = tuple(int(round(v)) for v in uv[0])
    for i, c in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
        cv2.line(img, o2, tuple(int(round(v)) for v in uv[i + 1]), c, 2, cv2.LINE_AA)
    return img


FLANGE_TO_TCP_M = 0.1034      # fr3 flange -> fr3_hand_tcp along the tool z (franka_description)


def draw_tool_axis(rgb: np.ndarray, calib: dict, T_tcp: np.ndarray, T_tcp_tip: np.ndarray) -> np.ndarray:
    """Flange (magenta) -> TCP (yellow) -> modelled fingertip (red) on a copy of the frame.

    The flange is the sharpest landmark: the dot should sit on the lower edge
    of the white flange. The fingertip is config/gripper_geometry.yaml's
    point on the tool axis, so with the fingers open it lands between the
    pads, slightly past their tips.
    """
    import cv2

    img = np.ascontiguousarray(rgb).copy()
    pts = np.stack([T_tcp[:3, 3] - FLANGE_TO_TCP_M * T_tcp[:3, 2],
                    T_tcp[:3, 3],
                    (T_tcp @ T_tcp_tip)[:3, 3]])
    uv, front = project(pts, calib)
    if not front.all():
        return img
    q = [tuple(int(round(v)) for v in p) for p in uv]
    cv2.line(img, q[0], q[2], (255, 255, 255), 1, cv2.LINE_AA)
    for p, c in zip(q, [(255, 0, 255), (255, 255, 0), (255, 0, 0)]):
        cv2.circle(img, p, 3, c, -1, cv2.LINE_AA)
    return img


def save_rgb(path, rgb: np.ndarray):
    import cv2

    cv2.imwrite(str(path), cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR))
