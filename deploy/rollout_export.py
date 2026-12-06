"""Bake a rollout's camera MP4s into one shareable MP4.

Layout: every camera side by side (scaled to a common height), and under them a
strip with the rollout name / time / outcome, a progress bar and a gripper bar.
The gripper bar is the whole rollout's gripper reading (frames.npz, 1 = closed)
as a filled trace, with the same playhead as the progress bar, so you see both
where you are and what the gripper does next.

    python -m deploy.rollout_export ph_setfrz_ih_002 ph_sphere_ih_003 [--root rollouts] [--out export]

A rollout is named by its folder name or by <task>/<name>; the MP4 lands in
<out>/<task>/<name>.mp4.

Frame i of every camera MP4 is row i of frames.npz (see rollout_video.py), so the
videos are decoded in lockstep and never resynchronised.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from fractions import Fraction
from pathlib import Path
from typing import Callable

import av
import cv2
import numpy as np

HEIGHT = 360          # per-camera height in the export
STRIP = 92            # info + bars strip under the cameras
CRF = 20
BG = (24, 24, 23)
INK = (240, 240, 236)
MUTED = (150, 148, 140)
TRACK = (58, 58, 54)
PROGRESS = (229, 135, 57)   # BGR of #3987e5
GRIPPER = (38, 89, 217)     # BGR of #d95926
OUTCOME = {"success": (47, 179, 47), "partial": (32, 160, 217), "fail": (80, 80, 224)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _even(n: int) -> int:
    return n + (n & 1)


def _text(img, s, org, scale=0.55, color=INK, thick=1):
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def export_rollout(rollout_dir: str | Path, out_path: str | Path,
                   progress: Callable[[float], None] | None = None) -> Path:
    src = Path(rollout_dir)
    meta = json.loads((src / "rollout.json").read_text())
    cams = [c for c in meta.get("cameras", []) if (src / f"{c}.mp4").is_file()]
    if not cams:
        raise ValueError(f"{src.name}: no camera videos")
    fps = float(meta.get("fps") or 15.0)
    frames = np.load(src / "frames.npz") if (src / "frames.npz").is_file() else {}
    gripper = np.asarray(frames["gripper"], float) if "gripper" in frames else None
    stale = np.asarray(frames["stale"], bool) if "stale" in frames else None
    stale_cams = list(frames["cameras"]) if "cameras" in frames else []

    containers = [av.open(str(src / f"{c}.mp4")) for c in cams]
    try:
        streams = [c.streams.video[0] for c in containers]
        n = min(s.frames or 0 for s in streams) or int(meta.get("n_frames") or 0)
        if gripper is not None and n:
            n = min(n, len(gripper))
        widths = [_even(round(s.codec_context.width * HEIGHT / s.codec_context.height)) for s in streams]
        W, H = sum(widths), HEIGHT + STRIP

        # Static strip, drawn once: label, bar tracks, the full gripper trace.
        pad, label_w = 14, 92
        bx0, bx1 = pad + label_w, W - pad
        prog_y, grip_y, bar_h, grip_h = 42, 62, 8, 22
        strip = np.full((STRIP, W, 3), BG, np.uint8)
        name = src.name
        _text(strip, name, (pad, 24), 0.62, INK, 1)
        outcome = (meta.get("review") or {}).get("outcome")
        x_after = pad + cv2.getTextSize(name, FONT, 0.62, 1)[0][0] + 14
        if outcome:
            tw = cv2.getTextSize(outcome, FONT, 0.5, 1)[0][0]
            cv2.rectangle(strip, (x_after, 9), (x_after + tw + 14, 29), OUTCOME[outcome], -1)
            _text(strip, outcome, (x_after + 7, 24), 0.5, (255, 255, 255))
        _text(strip, "progress", (pad, prog_y + bar_h), 0.45, MUTED)
        _text(strip, "gripper", (pad, grip_y + 15), 0.45, MUTED)
        cv2.rectangle(strip, (bx0, prog_y), (bx1, prog_y + bar_h), TRACK, -1)
        cv2.rectangle(strip, (bx0, grip_y), (bx1, grip_y + grip_h), TRACK, -1)
        span = max(1, n - 1)
        if gripper is not None and n:
            g = np.clip(np.nan_to_num(gripper[:n]), 0.0, 1.0)
            xs = np.linspace(bx0, bx1, n)
            ys = grip_y + grip_h - g * grip_h
            poly = np.concatenate([[[bx0, grip_y + grip_h]], np.stack([xs, ys], 1), [[bx1, grip_y + grip_h]]])
            cv2.fillPoly(strip, [poly.round().astype(np.int32)], GRIPPER, cv2.LINE_AA)
            # a faint "closed" line at 0.5
            cv2.line(strip, (bx0, grip_y + grip_h // 2), (bx1, grip_y + grip_h // 2), (90, 90, 86), 1)
        else:
            _text(strip, "no gripper data", (bx0 + 6, grip_y + 15), 0.45, MUTED)

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(f".{out_path.stem}.part.mp4")
        out = av.open(str(tmp), "w")
        try:
            vs = out.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
            vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
            vs.options = {"crf": str(CRF), "preset": "veryfast", "movflags": "+faststart"}
            decoders = [c.decode(video=0) for c in containers]
            canvas = np.empty((H, W, 3), np.uint8)
            total = n / fps
            for i in range(n):
                try:
                    imgs = [next(d).to_ndarray(format="bgr24") for d in decoders]
                except StopIteration:
                    break
                x = 0
                for j, (img, w) in enumerate(zip(imgs, widths)):
                    canvas[:HEIGHT, x:x + w] = cv2.resize(img, (w, HEIGHT), interpolation=cv2.INTER_AREA)
                    _text(canvas, cams[j], (x + 8, 22), 0.55, (255, 255, 255), 2)
                    if stale is not None and cams[j] in stale_cams and stale[i, stale_cams.index(cams[j])]:
                        _text(canvas, "STALE", (x + w - 70, 22), 0.55, (60, 60, 230), 2)
                    x += w
                canvas[HEIGHT:] = strip
                s = canvas[HEIGHT:]
                px = int(round(bx0 + (bx1 - bx0) * i / span))
                cv2.rectangle(s, (bx0, prog_y), (px, prog_y + bar_h), PROGRESS, -1)
                cv2.line(s, (px, prog_y - 3), (px, grip_y + grip_h + 2), INK, 2)
                t = f"{i / fps:5.1f} / {total:.1f} s   frame {i}/{n - 1}"
                if gripper is not None:
                    t += f"   gripper {gripper[i]:.2f}"
                tw = cv2.getTextSize(t, FONT, 0.5, 1)[0][0]
                _text(s, t, (W - pad - tw, 24), 0.5, MUTED)
                for pkt in vs.encode(av.VideoFrame.from_ndarray(canvas, format="bgr24")):
                    out.mux(pkt)
                if progress and (i % 75 == 0 or i == n - 1):
                    progress((i + 1) / n)
            for pkt in vs.encode():
                out.mux(pkt)
        finally:
            out.close()
        os.replace(tmp, out_path)
        return out_path
    finally:
        for c in containers:
            c.close()


def main(argv=None):
    p = argparse.ArgumentParser(description="Export rollouts as one merged MP4 each")
    p.add_argument("rollouts", nargs="+", help="rollout folder names (or a regex with --match)")
    p.add_argument("--root", type=Path, default=Path("rollouts"))
    p.add_argument("--out", type=Path, default=Path("export"))
    p.add_argument("--match", action="store_true", help="treat arguments as regexes over folder names")
    a = p.parse_args(argv)
    from deploy.rollout_video import find_rollouts

    found = find_rollouts(a.root)
    if a.match:
        picked = [n for n in found if any(re.search(r, n) for r in a.rollouts)]
    else:
        picked = []
        for want in a.rollouts:
            hits = [n for n in found if n == want or n.rpartition("/")[2] == want]
            if len(hits) != 1:
                raise SystemExit(f"{want}: " + ("no such rollout under " + str(a.root) if not hits
                                               else "in several tasks, name one: " + ", ".join(hits)))
            picked += hits
    for name in picked:
        out = export_rollout(found[name], a.out / f"{name}.mp4",
                             lambda f, name=name: print(f"\r{name}: {f:4.0%}", end="", flush=True))
        print(f"\r{name}: -> {out}")


if __name__ == "__main__":
    main()
