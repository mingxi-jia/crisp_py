"""Local review GUI for deploy rollouts (the folders deploy/rollout_video.py writes).

Run with ``python -m deploy.rollout_review [--root rollouts]`` and open the URL.

Lists every ``<root>/<task>/<title>_NNN/`` that has a rollout.json (and any
still directly in the root), grouped by task and title,
plays all camera MP4s on one cursor, charts frames.npz (TCP position, gripper,
stale cameras) and shows the run metadata. The only write is a ``review`` key
({outcome, notes}) merged into a rollout's rollout.json when you tag it, so a
per-title success rate falls out of the list. The root is rescanned on every
index request, so rollouts recorded while the page is open appear on refresh.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file

OUTCOMES = ("success", "partial", "fail", None)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f":
            value = np.where(np.isfinite(value), value, np.nan)
            return [_jsonable(v) for v in value.tolist()]
        return value.tolist()
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


class RolloutStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self._thumbs: dict[tuple[str, float], bytes] = {}
        self._lock = threading.Lock()

    def path(self, rollout_id: str) -> Path:
        # A rollout id is "<task>/<name>", or "<name>" for one directly in the
        # root; refuse anything that could escape the root.
        parts = rollout_id.split("/")
        if len(parts) > 2 or any(not s or s.startswith(".") for s in parts):
            abort(404)
        p = self.root / rollout_id
        if not (p / "rollout.json").is_file():
            abort(404, description=f"unknown rollout {rollout_id!r}")
        return p

    @staticmethod
    def meta(path: Path) -> dict:
        return json.loads((path / "rollout.json").read_text())

    def index(self) -> list[dict]:
        items = []
        from deploy.rollout_video import find_rollouts

        for rid, p in find_rollouts(self.root).items():
            task = rid.rpartition("/")[0]
            try:
                m = self.meta(p)
            except (OSError, json.JSONDecodeError):
                continue  # half-written by a rollout still finishing
            review = m.get("review") or {}
            items.append({
                "id": rid,
                "task": task,
                # The folder name is the label of record: folders get renamed by
                # hand after a mislabelled run, and rollout.json keeps the old title.
                "title": re.sub(r"_\d+$", "", rid),      # "<task>/<title>": the list groups on it
                "recorded_title": m.get("title"),
                "start": m.get("start", ""),
                "seconds": m.get("video_seconds") or 0.0,
                "n_frames": m.get("n_frames") or 0,
                "status": m.get("status", ""),
                "inferences": m.get("inferences"),
                "cameras": self.cameras(p, m),
                "outcome": review.get("outcome"),
                "notes": review.get("notes", ""),
                "video_error": m.get("video_error"),
            })
        return items

    @staticmethod
    def cameras(path: Path, meta: dict) -> list[str]:
        names = meta.get("cameras") or []
        return [c for c in names if (path / f"{c}.mp4").is_file()]

    def frames(self, path: Path) -> dict:
        f = path / "frames.npz"
        if not f.is_file():
            return {}
        with np.load(f) as z:
            return {k: _jsonable(z[k]) for k in z.files}

    def thumbnail(self, rollout_id: str) -> bytes:
        path = self.path(rollout_id)
        meta = self.meta(path)
        cams = self.cameras(path, meta)
        if not cams:
            abort(404)
        cam = "agentview" if "agentview" in cams else cams[0]
        video = path / f"{cam}.mp4"
        key = (rollout_id, video.stat().st_mtime)
        with self._lock:
            if key in self._thumbs:
                return self._thumbs[key]
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 3)  # frame 0 is often black/home pose
        ok, img = cap.read()
        cap.release()
        if not ok:
            abort(404)
        img = cv2.resize(img, (160, int(160 * img.shape[0] / img.shape[1])))
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        data = enc.tobytes()
        with self._lock:
            self._thumbs[key] = data
        return data

    def save_review(self, rollout_id: str, outcome, notes: str) -> dict:
        path = self.path(rollout_id)
        with self._lock:
            # Re-read from disk so keys written by anything else are never dropped.
            meta = self.meta(path)
            meta["review"] = {"outcome": outcome, "notes": notes}
            fd, tmp = tempfile.mkstemp(dir=path, prefix=".rollout.", suffix=".json")
            with os.fdopen(fd, "w") as fh:
                json.dump(meta, fh, indent=2)
                fh.write("\n")
            os.replace(tmp, path / "rollout.json")
        return meta["review"]


class Exporter:
    """One background worker baking merged MP4s (deploy/rollout_export.py) in order."""

    def __init__(self, store: RolloutStore, out_dir: str | Path):
        self.store, self.out_dir = store, Path(out_dir).resolve()
        self.jobs: dict[str, dict] = {}   # rollout id -> {state, progress, path, error}
        self._queue: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, ids: list[str]) -> None:
        for rid in ids:
            self.store.path(rid)  # 404 on unknown ids before anything is queued
        with self._lock:
            for rid in ids:
                if self.jobs.get(rid, {}).get("state") in ("queued", "running"):
                    continue
                self.jobs[rid] = {"state": "queued", "progress": 0.0, "path": None, "error": None}
                self._queue.put(rid)

    def status(self) -> dict:
        with self._lock:
            jobs = {k: dict(v) for k, v in self.jobs.items()}
        # An export is <out>/<rollout id>.mp4. One made before the task folders
        # existed is <out>/<name>.mp4 and still counts for that rollout.
        from deploy.rollout_video import find_rollouts
        files = ({str(p.relative_to(self.out_dir).with_suffix("")) for p in self.out_dir.rglob("*.mp4")
                  if not p.name.startswith(".")} if self.out_dir.is_dir() else set())
        existing = sorted(rid for rid in find_rollouts(self.store.root)
                          if rid in files or rid.rpartition("/")[2] in files)
        return {"out_dir": str(self.out_dir), "jobs": jobs, "existing": existing}

    def _set(self, rid, **kw):
        with self._lock:
            self.jobs[rid].update(kw)

    def _run(self):
        from deploy.rollout_export import export_rollout
        while True:
            rid = self._queue.get()
            self._set(rid, state="running")
            try:
                out = export_rollout(self.store.root / rid, self.out_dir / f"{rid}.mp4",
                                     lambda f: self._set(rid, progress=f))
                self._set(rid, state="done", progress=1.0, path=str(out))
            except Exception as exc:  # report it in the UI, keep the worker alive
                self._set(rid, state="error", error=f"{type(exc).__name__}: {exc}")


def create_app(root: str | Path, export_dir: str | Path | None = None) -> Flask:
    store = RolloutStore(root)
    exporter = Exporter(store, export_dir or store.root.parent / "export")
    app = Flask(__name__)

    @app.post("/api/export")
    def export_start():
        body = request.get_json(silent=True)
        ids = body.get("ids") if isinstance(body, dict) else None
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
            abort(400, description="expected {'ids': [rollout id, ...]}")
        exporter.submit(ids)
        return jsonify(exporter.status())

    @app.get("/api/export")
    def export_status():
        return jsonify(exporter.status())

    @app.get("/")
    def page():
        return send_file(Path(__file__).with_name("rollout_review.html"), mimetype="text/html")

    @app.get("/api/rollouts")
    def rollouts():
        return jsonify({"root": str(store.root), "rollouts": store.index()})

    @app.get("/api/rollout/<path:rollout_id>")
    def rollout(rollout_id):
        path = store.path(rollout_id)
        meta = store.meta(path)
        return jsonify({"id": rollout_id, "meta": meta, "cameras": store.cameras(path, meta),
                        "frames": store.frames(path)})

    @app.get("/video/<path:rollout_id>/<camera>.mp4")
    def video(rollout_id, camera):
        path = store.path(rollout_id)
        if camera not in store.cameras(path, store.meta(path)):
            abort(404)
        # conditional=True gives the browser 206 range responses, i.e. seeking.
        return send_file(path / f"{camera}.mp4", mimetype="video/mp4", conditional=True)

    @app.get("/thumb/<path:rollout_id>.jpg")
    def thumb(rollout_id):
        return Response(store.thumbnail(rollout_id), mimetype="image/jpeg",
                        headers={"Cache-Control": "max-age=3600"})

    @app.post("/api/rollout/<path:rollout_id>/review")
    def review(rollout_id):
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or body.get("outcome") not in OUTCOMES or \
                not isinstance(body.get("notes", ""), str):
            abort(400, description="expected {'outcome': success|partial|fail|null, 'notes': str}")
        return jsonify(store.save_review(rollout_id, body["outcome"], body.get("notes", "")))

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description="Review deploy rollout videos locally")
    parser.add_argument("--root", type=Path, default=Path("rollouts"))
    parser.add_argument("--export-dir", type=Path, default=None,
                        help="where merged MP4s go (default: <root>/../export)")
    parser.add_argument("--port", type=int, default=7200)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    app = create_app(args.root, args.export_dir)
    print(f"Rollout review ({args.root.resolve()}): http://{args.host}:{args.port}/", flush=True)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
