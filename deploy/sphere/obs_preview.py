"""--obs-preview for deploy/deploy_sphere.py: what the policy got, and a gate before it moves.

A small local web server (stdlib, a daemon thread). After every inference the
control loop publishes:

  * the request exactly as sent: the 224x224 side RGB and depth, the wrist RGB,
    the cam4 poses and gripper commands at [t-1, t], which cameras are masked;
  * the sphere: the side cameras' points z-buffered onto a HEALPix sphere
    centred at the wrist camera, with the wrist image laid on by direction,
    the way third_party/egoNPC/npc/policy/vla1_policy.py builds it (workspace
    box, nearest point per pixel). Drawn as an equirectangular map in the
    wrist camera's frame: centre = where cam4 looks, right = its +x, up = its -y.
    The plan's future cam4 positions are dotted on it (green: the steps that
    will run, orange: the rest of the horizon);
  * the plan on the raw side frames, as the dry run's plan_*.png.

Then the loop BLOCKS until the page says go: the Proceed button or Space.
"End rollout" (or r in the terminal) ends the rollout without executing the
chunk. "Auto" proceeds by itself from then on, still updating the page.

Nothing here opens a browser; the URL is printed once.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from deploy.sphere import preprocess as pp

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "obs_preview.html")
DEFAULT_WORKSPACE = [[-0.3, -0.9, -0.03], [1.3, 0.9, 1.0]]
CV_TO_SPHERE = np.array([1.0, -1.0, -1.0])     # OpenCV camera axes <-> the sphere's (MuJoCo) axes


# ---------------------------------------------------------------- rendering
def _u8(chw: np.ndarray) -> np.ndarray:
    """float 3xHxW in [0, 1] -> uint8 HxWx3."""
    return np.clip(np.moveaxis(np.asarray(chw), 0, -1) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def depth_vis(depth_m: np.ndarray, max_m: float = 1.5) -> np.ndarray:
    """Metres -> turbo RGB, invalid (0) black."""
    import cv2

    d = np.asarray(depth_m, np.float32)
    v = np.clip(d / max(max_m, 1e-3), 0, 1)
    img = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1].copy()
    img[d <= 0.05] = 0
    return img


def _label(img: np.ndarray, text: str, color=(255, 80, 80)) -> np.ndarray:
    import cv2

    img = np.ascontiguousarray(img).copy()
    cv2.putText(img, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return img


def side_points(request: dict, workspace=None, stride: int = 2):
    """Every valid side camera's points in W (N, 3) with their colours (N, 3) uint8."""
    ws = np.asarray(workspace or DEFAULT_WORKSPACE, float)
    vv, uu = np.mgrid[0:pp.SIZE:stride, 0:pp.SIZE:stride]
    P, C = [], []
    for j in range(len(request["side_rgb"])):
        if request["side_valid"][j] < 0.5:
            continue
        K, E = np.asarray(request["side_K"][j], float), np.asarray(request["side_E"][j], float)
        z = np.asarray(request["side_depth"][j], float)[vv, uu]
        m = z > 0.05
        ray = np.stack([(uu[m] + 0.5 - K[0, 2]) / K[0, 0], (vv[m] + 0.5 - K[1, 2]) / K[1, 1],
                        np.ones(m.sum())], -1)
        p = (ray * z[m][:, None]) @ E[:3, :3].T + E[:3, 3]
        inside = np.all((p > ws[0]) & (p < ws[1]), axis=1)
        rgb = request["side_rgb"][j][:, vv[m], uu[m]].T
        P.append(p[inside])
        C.append(np.clip(rgb[inside] * 255.0 + 0.5, 0, 255).astype(np.uint8))
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    return np.concatenate(P), np.concatenate(C)


class SphereRender:
    """HEALPix z-buffer at the wrist camera, drawn as an equirectangular map."""

    def __init__(self, nside: int = 32, width: int = 720, wrist_K: np.ndarray | None = None):
        self.nside = int(nside)
        self.width, self.height = int(width), int(width) // 2
        self.wrist_K = wrist_K
        lon = (np.arange(self.width) + 0.5) / self.width * 2 * np.pi - np.pi
        lat = np.pi / 2 - (np.arange(self.height) + 0.5) / self.height * np.pi
        LON, LAT = np.meshgrid(lon, lat)
        d_cv = np.stack([np.cos(LAT) * np.sin(LON), -np.sin(LAT), np.cos(LAT) * np.cos(LON)], -1)
        self.pix_img = self.pix_of(d_cv.reshape(-1, 3) * CV_TO_SPHERE).reshape(self.height, self.width)
        try:
            import healpy as hp

            self.npix = hp.nside2npix(self.nside)
            self.dirs_cv = np.stack(hp.pix2vec(self.nside, np.arange(self.npix), nest=True), -1) * CV_TO_SPHERE
        except ImportError:        # fallback: the map's own pixels stand in for the HEALPix ones
            self.npix = self.width * self.height
            self.dirs_cv = d_cv.reshape(-1, 3)

    def pix_of(self, v_sphere: np.ndarray) -> np.ndarray:
        try:
            import healpy as hp

            return hp.vec2pix(self.nside, *np.asarray(v_sphere, float).T, nest=True)
        except ImportError:
            v = np.asarray(v_sphere, float) * CV_TO_SPHERE
            lon = np.arctan2(v[:, 0], v[:, 2])
            lat = np.arctan2(-v[:, 1], np.hypot(v[:, 0], v[:, 2]))
            i = np.clip(((np.pi / 2 - lat) / np.pi * self.height).astype(int), 0, self.height - 1)
            j = np.clip(((lon + np.pi) / (2 * np.pi) * self.width).astype(int), 0, self.width - 1)
            return i * self.width + j

    def to_px(self, d_cv: np.ndarray) -> np.ndarray:
        """Directions in the cam4 OpenCV frame (N, 3) -> map pixels (N, 2)."""
        d = d_cv / np.linalg.norm(d_cv, axis=-1, keepdims=True).clip(1e-9)
        lon = np.arctan2(d[:, 0], d[:, 2])
        lat = np.arcsin(np.clip(-d[:, 1], -1, 1))
        return np.stack([(lon + np.pi) / (2 * np.pi) * self.width,
                         (np.pi / 2 - lat) / np.pi * self.height], -1)

    def render(self, request: dict, workspace=None, plan_W=None, exec_steps: int = 7,
               max_dist: float = 1.5) -> dict:
        """-> {'sphere': RGB map, 'sphere_dist': distance map, 'stats': {...}}."""
        import cv2

        c = np.asarray(request["eef_pos"][-1], float)
        from scipy.spatial.transform import Rotation

        R = Rotation.from_quat(np.asarray(request["eef_quat"][-1], float)).as_matrix()   # cam4 (OpenCV) in W
        P, C = side_points(request, workspace)
        v_cv = (P - c) @ R
        r = np.linalg.norm(v_cv, axis=1)
        keep = r > 0.02
        v_cv, r, C = v_cv[keep], r[keep], C[keep]
        pix = self.pix_of(v_cv * CV_TO_SPHERE)
        order = np.lexsort((r, pix))            # by pixel, nearest first
        first = np.ones(len(order), bool)
        first[1:] = pix[order][1:] != pix[order][:-1]
        sel = order[first]
        col = np.zeros((self.npix, 3), np.uint8)
        dist = np.zeros(self.npix, np.float32)
        occ = np.zeros(self.npix, bool)
        col[pix[sel]], dist[pix[sel]], occ[pix[sel]] = C[sel], r[sel], True

        wocc = np.zeros(self.npix, bool)
        if self.wrist_K is not None and request["has_wrist"][0] > 0.5:
            K = self.wrist_K
            d = self.dirs_cv
            front = d[:, 2] > 1e-6
            u = np.where(front, K[0, 0] * d[:, 0] / np.where(front, d[:, 2], 1) + K[0, 2], -1)
            v = np.where(front, K[1, 1] * d[:, 1] / np.where(front, d[:, 2], 1) + K[1, 2], -1)
            wocc = front & (u >= 0) & (u < pp.SIZE) & (v >= 0) & (v < pp.SIZE)
            w = _u8(request["wrist_rgb"])
            wcol = np.zeros((self.npix, 3), np.uint8)
            wcol[wocc] = w[v[wocc].astype(int), u[wocc].astype(int)]
        else:
            wcol = None

        bg = np.array([28, 28, 34], np.uint8)
        img = np.where(occ[:, None], col, bg)
        if wcol is not None:          # the wrist pixels over the points, slightly see-through
            img = np.where(wocc[:, None], (0.75 * wcol + 0.25 * img).astype(np.uint8), img)
        sphere = img[self.pix_img]
        dimg = depth_vis(dist, max_dist)[self.pix_img]

        for im in (sphere, dimg):
            if wcol is not None:      # outline of the wrist camera's field of view
                edge = wocc[self.pix_img].astype(np.uint8)
                cnts, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(im, cnts, -1, (255, 255, 255), 1, cv2.LINE_AA)
            for x in (0.25, 0.5, 0.75):
                cv2.line(im, (int(x * self.width), 0), (int(x * self.width), self.height), (90, 90, 90), 1)
            cv2.line(im, (0, self.height // 2), (self.width, self.height // 2), (90, 90, 90), 1)
            if plan_W is not None:
                pos = np.asarray(plan_W, float)[:, :3]
                d_cv = (pos - c) @ R
                ok = np.linalg.norm(d_cv, axis=1) > 1e-3
                uv = self.to_px(np.where(ok[:, None], d_cv, [[0, 0, 1]]))
                for i in reversed(range(len(pos))):     # executed steps drawn last, on top
                    if not ok[i] or i == 0:
                        continue
                    colr = (0, 255, 0) if 1 <= i <= exec_steps else (255, 160, 0)
                    cv2.circle(im, (int(uv[i, 0]), int(uv[i, 1])), 3, colr, -1, cv2.LINE_AA)
        return {"sphere": sphere, "sphere_dist": dimg,
                "stats": {"points": int(len(P)), "sphere_pixels": int(self.npix),
                          "filled": round(float(occ.mean()), 4), "wrist_pixels": int(wocc.sum()),
                          "nside": self.nside}}


def build_payload(request: dict, policy, conf: dict, obs, step: int, episode: int,
                  render: SphereRender, plan_images: dict | None = None) -> dict:
    """Images + numbers for one inference."""
    max_d = float(conf.get("max_depth_m", 1.5))
    images, labels = {}, {}
    for j, name in enumerate(policy.side_names):
        valid = request["side_valid"][j] > 0.5
        rgb, dep = _u8(request["side_rgb"][j]), depth_vis(request["side_depth"][j], max_d)
        images[f"in_rgb_{name}"] = rgb if valid else _label(rgb, "DROPPED")
        images[f"in_depth_{name}"] = dep if valid else _label(dep, "DROPPED")
        labels[f"in_rgb_{name}"], labels[f"in_depth_{name}"] = f"{name} rgb 224", f"{name} depth 224"
    w = _u8(request["wrist_rgb"])
    images["in_rgb_wrist"] = w if request["has_wrist"][0] > 0.5 else _label(w, "DROPPED")
    labels["in_rgb_wrist"] = f"{policy.wrist_name} rgb 224"

    plan = policy.last_plan_W
    sph = render.render(request, policy.server_metadata.get("workspace"), plan, policy.exec_steps, max_d)
    images["sphere"], images["sphere_dist"] = sph["sphere"], sph["sphere_dist"]
    labels["sphere"] = "sphere at cam4 (side points z-buffered, wrist image outlined)"
    labels["sphere_dist"] = "sphere distance from cam4"
    for name, img in (plan_images or {}).items():
        images[f"plan_{name}"] = img
        labels[f"plan_{name}"] = f"plan on raw {name}"

    exec_rows = plan[1:1 + policy.exec_steps] if plan is not None else np.zeros((0, 10))
    T_now = policy.tcp_T(obs)
    first = policy.tcp_from_action(exec_rows[0]) if len(exec_rows) else T_now
    last = policy.tcp_from_action(exec_rows[-1]) if len(exec_rows) else T_now
    meta = policy.server_metadata
    info = {
        "episode": episode, "step": step, "inference": policy.n_inferences,
        "infer_ms": None if policy.last_inference_ms is None else round(policy.last_inference_ms, 1),
        "checkpoint": os.path.basename(str(meta.get("checkpoint") or conf.get("checkpoint") or "")),
        "vla_space": meta.get("vla_space"), "instruction": meta.get("instruction"),
        "dropped": list(policy.dropped), "table_z": round(policy.table_z, 4),
        "eef_pos_W": np.round(request["eef_pos"], 4).tolist(),
        "eef_quat_W": np.round(request["eef_quat"], 4).tolist(),
        "gripper_cmd": np.round(request["gripper_cmd"], 2).tolist(),
        "plan_grip": "".join("C" if g > 0 else "o" for g in exec_rows[:, 9]),
        "chunk_first_step_mm": round(1e3 * float(np.linalg.norm(first[:3, 3] - T_now[:3, 3])), 1),
        "chunk_travel_mm": round(1e3 * float(np.linalg.norm(last[:3, 3] - T_now[:3, 3])), 1),
        "sphere": sph["stats"],
    }
    return {"images": images, "labels": labels, "info": info}


# ---------------------------------------------------------------- server
def _jpeg_b64(rgb: np.ndarray) -> str:
    import cv2

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 92])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


class ObsPreview:
    """The page's state, and the gate the control loop waits on."""

    def __init__(self, host: str = "127.0.0.1", port: int = 7014):
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self.seq = 0
        self.waiting = False
        self.decision = None          # "proceed" / "end" for the current seq
        self.auto = False
        self.status = "starting"
        self._payload = {"images": {}, "labels": {}, "info": {}}
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body: bytes, ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path, _, query = self.path.partition("?")
                if path == "/":
                    with open(PAGE, "rb") as f:
                        return self._send(200, f.read(), "text/html; charset=utf-8")
                if path == "/state":
                    since = -1
                    for kv in query.split("&"):
                        if kv.startswith("since="):
                            try:
                                since = int(kv[6:])
                            except ValueError:
                                pass
                    return self._send(200, json.dumps(preview.state(since)).encode())
                self._send(404, b"{}")

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    body = {}
                if self.path == "/proceed":
                    ok = preview.decide("proceed", body.get("seq"))
                elif self.path == "/end":
                    ok = preview.decide("end", body.get("seq"))
                elif self.path == "/auto":
                    ok = preview.set_auto(bool(body.get("on")))
                else:
                    return self._send(404, b"{}")
                self._send(200, json.dumps({"ok": ok}).encode())

        self.httpd = ThreadingHTTPServer((host, int(port)), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://{'localhost' if host in ('0.0.0.0', '127.0.0.1') else host}:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, name="obs-preview", daemon=True).start()

    # -- page side -------------------------------------------------------
    def state(self, since: int) -> dict:
        with self._lock:
            out = {"seq": self.seq, "waiting": self.waiting, "auto": self.auto, "status": self.status,
                   "info": self._payload["info"]}
            if since != self.seq:
                out["labels"] = self._payload["labels"]
                out["images"] = self._payload.get("jpeg", {})
            return out

    def decide(self, what: str, seq) -> bool:
        with self._cv:
            if not self.waiting or (seq is not None and int(seq) != self.seq):
                return False
            self.decision = what
            self._cv.notify_all()
            return True

    def set_auto(self, on: bool) -> bool:
        with self._cv:
            self.auto = on
            if on and self.waiting and self.decision is None:
                self.decision = "proceed"
            self._cv.notify_all()
            return True

    # -- control-loop side -----------------------------------------------
    def set_status(self, text: str):
        with self._lock:
            self.status = text

    def publish(self, payload: dict):
        jpeg = {k: _jpeg_b64(v) for k, v in payload["images"].items()}
        with self._cv:
            self.seq += 1
            self._payload = {"info": payload["info"], "labels": payload["labels"], "jpeg": jpeg}
            self.decision = None
            self.waiting = True
            self.status = "waiting for proceed"

    def wait(self, poll_keys=None) -> str:
        """Block until the page decides. Returns "proceed" or "end".

        poll_keys() -> the terminal keys since the last call: r ends the
        rollout, Space proceeds. Ctrl+C raises KeyboardInterrupt as usual.
        """
        try:
            while True:
                with self._cv:
                    if self.auto and self.decision is None:
                        self.decision = "proceed"
                    if self.decision is not None:
                        return self.decision
                    self._cv.wait(0.05)
                    if self.decision is not None:
                        return self.decision
                keys = poll_keys() if poll_keys is not None else ""
                if "r" in keys or " " in keys:
                    with self._cv:
                        self.decision = "end" if "r" in keys else "proceed"
                        return self.decision
        finally:
            with self._cv:
                self.waiting = False
                self.status = {"proceed": "executing", "end": "rollout ended"}.get(self.decision, "stopped")

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def wait_until(preview: ObsPreview, poll_keys=None, clock=time.perf_counter) -> tuple[str, float]:
    """preview.wait, timed: (decision, seconds waited)."""
    t = clock()
    d = preview.wait(poll_keys)
    return d, clock() - t
