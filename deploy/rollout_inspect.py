"""Browser viewer for one rollout: the videos over the commanded-vs-measured error.

    python -m deploy.rollout_inspect                       # then open http://127.0.0.1:7012
    python -m deploy.rollout_inspect rollouts/pod_cotrain_setfrz_001

Type (or pick) a rollout folder in the page and press Load. The folder is what
deploy/deploy_sphere.py writes: rollout.json, frames.npz, one MP4 per camera
and commands.csv (deploy/command_log.py). The page shows the camera videos on
one cursor, a progress bar, and under it -- on the same time axis, so a spike
lines up with what the cameras saw -- the position and rotation error
(commanded minus measured), commanded vs measured x / y / z, and the gripper.

Time axis: video time. Each commands.csv row is placed by its server timestamp
against the wall time of the video frames in frames.npz, so the plots follow
the video even where the recorder ran late.

A rollout recorded before commands.csv existed still loads: videos plus the
measured TCP from frames.npz, no error plots. Read-only; nothing is written.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, request, send_file

REPO = Path(__file__).resolve().parent.parent
MAX_POINTS = 12000          # per series sent to the page; longer logs are thinned evenly


def resolve(path: str) -> Path:
    """A rollout folder from what was typed: absolute, ~, or relative to the repo."""
    p = Path(path.strip()).expanduser()
    p = p if p.is_absolute() else REPO / p
    p = p.resolve()
    if p.is_file():                 # a file inside the folder was pasted
        p = p.parent
    if not p.is_dir():              # rollouts/<name> from before the task folders
        moved = sorted(p.parent.glob(f"*/{p.name}/rollout.json"))
        if len(moved) == 1:
            p = moved[0].parent
    return p


def _clean(a) -> list:
    """Floats for JSON: NaN / inf become null."""
    a = np.asarray(a, dtype=np.float64)
    return [None if not np.isfinite(v) else round(float(v), 5) for v in a]


def cameras_of(d: Path, meta: dict) -> list[str]:
    names = [c for c in (meta.get("cameras") or []) if (d / f"{c}.mp4").is_file()]
    return names or sorted(p.stem for p in d.glob("*.mp4"))


def load_rollout(d: Path) -> dict:
    if not d.is_dir():
        raise FileNotFoundError(f"{d} is not a folder")
    meta = json.loads((d / "rollout.json").read_text()) if (d / "rollout.json").is_file() else {}
    cams = cameras_of(d, meta)
    if not cams:
        raise FileNotFoundError(f"no camera MP4s in {d}")
    fps = float(meta.get("fps") or 15.0)
    notes = []

    frames_t = None
    measured_only = None
    if (d / "frames.npz").is_file():
        z = np.load(d / "frames.npz")
        frames_t = np.asarray(z["t"], dtype=np.float64)
        if "tcp_pos" in z.files and len(frames_t):
            measured_only = (np.arange(len(frames_t)) / fps, np.asarray(z["tcp_pos"], dtype=np.float64),
                             np.asarray(z["gripper"], dtype=np.float64) if "gripper" in z.files else None)
    n_frames = int(len(frames_t)) if frames_t is not None else int(meta.get("n_frames") or 0)
    duration = n_frames / fps if n_frames else float(meta.get("video_seconds") or 0.0)

    series, has_commands = {}, False
    csv = d / "commands.csv"
    if csv.is_file():
        import pandas as pd
        from scipy.spatial.transform import Rotation as R

        df = pd.read_csv(csv)
        df = df[np.isfinite(df["cmd_x"]) & np.isfinite(df["meas_x"])]
        if len(df):
            if frames_t is not None and len(frames_t) > 1:
                ts = df["state_ts"].to_numpy()
                inside = (ts >= frames_t[0]) & (ts <= frames_t[-1])
                if inside.sum() < len(df):
                    notes.append(f"{int(len(df) - inside.sum())} log rows fall outside the video and are not shown")
                df, ts = df[inside], ts[inside]
                vt = np.interp(ts, frames_t, np.arange(len(frames_t)) / fps)
            else:
                vt = df["t"].to_numpy() - float(df["t"].iloc[0])
                notes.append("no frames.npz: plots are placed by log time, alignment with the video is approximate")
        if len(df):
            step = max(1, int(np.ceil(len(df) / MAX_POINTS)))
            if step > 1:
                notes.append(f"plots show every {step}th log row")
            df, vt = df.iloc[::step], vt[::step]
            cmd = df[["cmd_x", "cmd_y", "cmd_z"]].to_numpy()
            meas = df[["meas_x", "meas_y", "meas_z"]].to_numpy()
            rot = np.degrees((R.from_quat(df[["cmd_qx", "cmd_qy", "cmd_qz", "cmd_qw"]].to_numpy())
                              * R.from_quat(df[["meas_qx", "meas_qy", "meas_qz", "meas_qw"]].to_numpy()).inv()
                              ).as_rotvec())
            err = 1e3 * (cmd - meas)
            g_meas = (df["gripper_open_meas"] if "gripper_open_meas" in df
                      else 1.0 - df["gripper_meas"]).to_numpy(dtype=np.float64)
            series = {"t": _clean(vt),
                      "err": [_clean(err[:, i]) for i in range(3)],
                      "err_norm": _clean(np.linalg.norm(err, axis=1)),
                      "rot": [_clean(rot[:, i]) for i in range(3)],
                      "rot_norm": _clean(np.linalg.norm(rot, axis=1)),
                      "cmd": [_clean(1e3 * cmd[:, i]) for i in range(3)],
                      "meas": [_clean(1e3 * meas[:, i]) for i in range(3)],
                      "grip_cmd": _clean(df["gripper_cmd"].to_numpy(dtype=np.float64)),
                      "grip_meas": _clean(g_meas),
                      "limited": [i for i, v in enumerate(df["lead_clamped"].to_numpy()) if v]}
            has_commands = True
    if not has_commands:
        notes.append("no commands.csv in this rollout (recorded before the command log existed, "
                     "or a dry run): only the measured pose is available, no error plots")
        if measured_only is not None:
            t, pos, grip = measured_only
            step = max(1, int(np.ceil(len(t) / MAX_POINTS)))
            series = {"t": _clean(t[::step]), "meas": [_clean(1e3 * pos[::step, i]) for i in range(3)]}
            if grip is not None:
                series["grip_meas"] = _clean(1.0 - grip[::step])   # frames.npz stores 1 = closed

    keep = ("title", "task", "checkpoint", "config", "status", "start", "rate_hz", "ticks",
            "inferences", "n_frames", "video_seconds", "late_frames", "commands", "review")
    return {"path": str(d), "name": d.name, "cameras": cams, "fps": fps, "n_frames": n_frames,
            "duration": duration, "has_commands": has_commands, "notes": notes, "series": series,
            "meta": {k: meta[k] for k in keep if k in meta}}


def recent(root: Path, limit: int = 60) -> list[str]:
    """Rollout folders under `root` (directly, or one task folder down), newest
    first, as paths relative to the repo where possible."""
    if not root.is_dir():
        return []
    dirs = [p for pat in ("*/", "*/*/") for p in root.glob(pat) if any(p.glob("*.mp4"))]
    # By the video's age: the folder's own time changes when it is moved or tagged.
    dirs.sort(key=lambda p: max(f.stat().st_mtime for f in p.glob("*.mp4")), reverse=True)
    out = []
    for p in dirs[:limit]:
        try:
            out.append(str(p.resolve().relative_to(REPO)))
        except ValueError:
            out.append(str(p.resolve()))
    return out


def create_app(root: Path, initial: str = "") -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def page():
        return send_file(Path(__file__).with_name("rollout_inspect.html"), mimetype="text/html")

    @app.get("/api/start")
    def start():
        return jsonify({"initial": initial, "root": str(root), "recent": recent(root)})

    @app.get("/api/load")
    def load():
        try:
            d = resolve(request.args.get("path", ""))
            data = load_rollout(d)
        except Exception as e:
            return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}"}), 400
        # Siblings, so the page can step to the previous / next rollout.
        sib = sorted(p.name for p in d.parent.iterdir() if p.is_dir() and any(p.glob("*.mp4")))
        i = sib.index(d.name) if d.name in sib else -1
        data["prev"] = str(d.parent / sib[i - 1]) if i > 0 else None
        data["next"] = str(d.parent / sib[i + 1]) if 0 <= i < len(sib) - 1 else None
        data["recent"] = recent(root) or recent(d.parent)
        return jsonify({"ok": True, **data})

    @app.get("/video")
    def video():
        d = resolve(request.args.get("path", ""))
        cam = request.args.get("cam", "")
        f = d / f"{cam}.mp4"
        if "/" in cam or cam.startswith(".") or not f.is_file():
            abort(404)
        # conditional=True gives 206 range responses, which is what makes seeking work.
        return send_file(f, mimetype="video/mp4", conditional=True)

    @app.get("/file")
    def raw():
        d = resolve(request.args.get("path", ""))
        name = request.args.get("name", "")
        if name not in ("commands.csv", "rollout.json"):
            abort(404)
        f = d / name
        if not f.is_file():
            abort(404)
        return send_file(f, as_attachment=(name == "commands.csv"), download_name=f"{d.name}_{name}")

    return app


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rollout", nargs="?", default="", help="rollout folder to open straight away")
    p.add_argument("--root", default=str(REPO / "rollouts"),
                   help="folder whose rollouts are offered in the path box (default: <repo>/rollouts)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7012)
    args = p.parse_args(argv)
    app = create_app(Path(args.root).expanduser().resolve(), args.rollout)
    print(f"rollout inspector: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
