#!/usr/bin/env python3
"""Episode inspector for pedal recordings (record/pedal_record.py).

    python -m record.inspect_data /media/<drive>/<dataset>
    python -m record.inspect_data              # asks for the folder

Same window and keys as the old crisp_py/record/inspect_raw_data.py, for the
new layout: <dataset>/<title>_NNN/{<cam>.mp4, <cam>_ir_left.mkv,
<cam>_ir_right.mkv, frames.npz, rollout.json}.

Spacemouse recordings (record/recorder.py, record/robot_recorder.py:
<dataset>/episode_NNNNNN/{video/<cam>.mp4, data.parquet, meta.json}) open too.
They hold colour only, so the IR columns are empty; with robot_recorder the
still samples were never written, so the time shown jumps over those pauses.

Layout
    header      episode name, task, status, BAD flag
    views       I toggles:
                  full  one row per camera: RGB | IR left | IR right
                  rgb   static cameras side by side, in-hand on the right
    bars        gripper (1 = closed), bad-mark, progress
    info        episode i/N, frame, time, decode progress, keys

Keys
    Left / Right   previous / next frame (Left on the first frame jumps to the last)
                         [ / ]   -/+ 1 second
    Up / Down      previous / next episode        N / P   next / previous episode
    Space          auto-play (runs on into the next episode, as before)
    R              back to the first frame
    I              toggle full (RGB + IR) / RGB-only view
    F              toggle the bad mark (bad.txt + "bad" in rollout.json)
    D              delete: move the episode to <dataset>/.trash (undo = move it back)
    Q / Esc        quit

Episodes without frames.npz (still recording, or the recorder was killed
before saving) are listed but skipped. A video that ends early shows
"video ends at frame K" past its end.
Frames decode in the background (one thread per file) into a JPEG cache at
display size, so stepping backwards through H.264 is instant; a frame not
decoded yet shows "decoding".

Every episode is decoded ahead, not just the one on screen: the current one
first, then outward from it (next, previous, next but one, ...), one episode
at a time, so Up / Down lands on an episode that is already decoded. The
caches stay in memory up to --cache-gb (default 8); past that the episodes
farthest from the current one are dropped and decode again when visited.
--no-preload decodes only the episode on screen, as before.
"""

from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

TILE_W = 640                    # display width of one view
FONT = cv2.FONT_HERSHEY_SIMPLEX
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 90]
# cv2.waitKeyEx codes (GTK/Qt on Linux, Win32). The old inspector's `& 0xFF`
# made Left == 'Q' (81); full codes avoid that.
KEYS = {"left": (65361, 2424832), "up": (65362, 2490368),
        "right": (65363, 2555904), "down": (65364, 2621440)}


# ------------------------------------------------------------------- dataset
class Episode:
    def __init__(self, path: Path):
        self.path, self.name = path, path.name
        self.meta_file = "rollout.json"
        if not (path / "rollout.json").exists():
            self._load_recorder_layout()
            return
        self.meta = json.loads((path / "rollout.json").read_text())
        self.cams: list[str] = list(self.meta.get("cameras") or self.meta.get("files", {}))
        self.files: dict = self.meta.get("files") or {c: {"color": f"{c}.mp4"} for c in self.cams}
        self.sizes = {c: tuple(d.get("size", (1280, 720))) for c, d in self.meta.get("devices", {}).items()}
        self.fps = float(self.meta.get("fps") or 15)
        z = np.load(path / "frames.npz")
        self.n = len(z["t"])
        self.t = z["t"] - z["t"][0] if self.n else np.zeros(0)
        self.gripper = z["gripper"] if "gripper" in z else np.full(self.n, np.nan)
        # Displayed as the closed fraction. Robot recordings store 1 = open
        # ("gripper_one_is" in rollout.json); older ones store 1 = closed.
        if self.meta.get("gripper_one_is") == "open":
            self.gripper = 1.0 - self.gripper
        self.width_mm = z["gripper_width_mm"] if "gripper_width_mm" in z else np.full(self.n, np.nan)
        self.stale = z["stale"].reshape(self.n, -1) if "stale" in z and self.n else np.zeros((self.n, len(self.cams)), bool)

    def _load_recorder_layout(self):
        """record/recorder.py layout: meta.json + data.parquet + video/<cam>.mp4."""
        import pyarrow.parquet as pq

        self.meta_file = "meta.json"
        self.meta = json.loads((self.path / "meta.json").read_text())
        cams = self.meta.get("cameras") or []
        self.cams = [c["name"] for c in cams]
        self.files = {c: {"color": f"video/{c}.mp4"} for c in self.cams}
        self.sizes = {c["name"]: (int(c["width"]), int(c["height"])) for c in cams}
        self.fps = float(self.meta.get("record_fps") or 15)
        self.meta.setdefault("start", str(self.meta.get("start_wall_time", ""))[:19].replace("T", " ") + " UTC")
        cols = ["timestamp", "gripper_value", "gripper_width_mm"] + [f"{c}_stale" for c in self.cams]
        t = pq.read_table(self.path / "data.parquet", columns=cols).to_pydict()
        num = lambda k: np.array([np.nan if v is None else v for v in t[k]], dtype=float)
        ts = num("timestamp")
        self.n = len(ts)
        self.t = ts - ts[0] if self.n else np.zeros(0)
        # Stored as the robot server's gripper_value, 1 = closed (same as pedal recordings).
        self.gripper, self.width_mm = num("gripper_value"), num("gripper_width_mm")
        self.stale = (np.array([[bool(v) for v in t[f"{c}_stale"]] for c in self.cams]).T.reshape(self.n, -1)
                      if self.n else np.zeros((0, len(self.cams)), bool))

    @property
    def bad(self) -> bool:
        return bool(self.meta.get("bad")) or (self.path / "bad.txt").exists()

    def set_bad(self, bad: bool):
        if bad:
            (self.path / "bad.txt").write_text("Bad quality data marked by user\n")
            self.meta["bad"] = True
        else:
            (self.path / "bad.txt").unlink(missing_ok=True)
            if self.meta_file == "meta.json":
                self.meta["bad"] = False       # the recorder format always carries the key
            else:
                self.meta.pop("bad", None)
        tmp = self.path / f".{self.meta_file}.tmp"
        tmp.write_text(json.dumps(self.meta, indent=2, default=str) + "\n")
        tmp.replace(self.path / self.meta_file)

    def tile_size(self, cam: str) -> tuple[int, int]:
        w, h = self.sizes.get(cam, (1280, 720))
        return TILE_W, round(TILE_W * h / w)


def find_episodes(root: Path) -> tuple[list[Path], list[str]]:
    ready, busy = [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if (d / "rollout.json").exists():
            (ready if (d / "frames.npz").exists() else busy).append(d)
        elif (d / "meta.json").exists() and (d / "data.parquet").exists():
            ready.append(d)                    # spacemouse recorder layout
    return ready, [d.name for d in busy]


# -------------------------------------------------------------------- decode
class FrameCache:
    """Decodes every stream of one episode in background threads into
    per-frame JPEGs at display size. get() never blocks."""

    def __init__(self, ep: Episode):
        import av  # noqa: F401  (fail early if PyAV is missing)

        self.ep = ep
        self.nbytes = 0                               # JPEG bytes held, for the memory budget
        self.stop = threading.Event()
        self.streams: dict[tuple[str, str], list] = {}
        self.done: dict[tuple[str, str], int] = {}
        self.errors: dict[tuple[str, str], str] = {}
        self.finished: set[tuple[str, str]] = set()   # decoder reached the end of the file
        self.threads = []
        for cam in ep.cams:
            for kind, fname in ep.files.get(cam, {}).items():
                key = (cam, kind)
                self.streams[key] = [None] * ep.n
                self.done[key] = 0
                th = threading.Thread(target=self._run, args=(key, ep.path / fname), daemon=True)
                th.start()
                self.threads.append(th)

    def _run(self, key, path: Path):
        import av

        cam, kind = key
        size = self.ep.tile_size(cam)
        gray = kind != "color"
        try:
            with av.open(str(path)) as c:
                s = c.streams.video[0]
                s.thread_type = "AUTO"
                for i, fr in enumerate(c.decode(s)):
                    if self.stop.is_set() or i >= self.ep.n:
                        break
                    img = fr.to_ndarray(format="gray" if gray else "bgr24")
                    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
                    buf = cv2.imencode(".jpg", img, JPEG)[1]
                    self.streams[key][i] = buf
                    self.nbytes += buf.nbytes
                    self.done[key] = i + 1
        except Exception as e:  # missing / truncated file: show it, keep going
            self.errors[key] = f"{type(e).__name__}: {e}"
        self.finished.add(key)

    def get(self, cam, kind, i):
        buf = self.streams.get((cam, kind), [None])[i] if (cam, kind) in self.streams else None
        if buf is None:
            return None
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)   # gray JPEG -> 3-channel BGR
        return img

    def progress(self) -> float:
        if not self.done:
            return 1.0
        return min(min(self.ep.n if k in self.finished else v for k, v in self.done.items())
                   / max(self.ep.n, 1), 1.0)

    @property
    def busy(self) -> bool:
        """Still decoding (and not told to stop)."""
        return not self.stop.is_set() and len(self.finished) < len(self.streams)

    def close(self):
        self.stop.set()


class CachePool:
    """One FrameCache per episode, kept across episode switches. The current
    episode always decodes; besides it, one more episode decodes at a time,
    nearest to the current one first, while the total stays under budget."""

    def __init__(self, episodes: list, budget_bytes: float, preload: bool = True):
        self.episodes, self.budget, self.preload = episodes, budget_bytes, preload
        self.caches: dict[int, FrameCache] = {}          # id(Episode) -> cache
        # Once something had to be dropped for room, preload nothing that far
        # out again until the current episode changes (else drop / reload loops).
        self._k, self._limit = None, None

    def get(self, k: int) -> FrameCache:
        ep = self.episodes[k]
        c = self.caches.get(id(ep))
        if c is None or c.stop.is_set():
            c = self.caches[id(ep)] = FrameCache(ep)
        return c

    def drop(self, ep) -> None:
        c = self.caches.pop(id(ep), None)
        if c is not None:
            c.close()

    def nbytes(self) -> int:
        return sum(c.nbytes for c in self.caches.values())

    def ready(self) -> int:
        """Episodes fully decoded and held."""
        return sum(1 for c in self.caches.values() if not c.busy and not c.stop.is_set())

    def working(self) -> bool:
        return any(c.busy for c in self.caches.values())

    def tick(self, k: int) -> None:
        """Call often: evicts over budget, then starts the next preload."""
        live = {id(e) for e in self.episodes}
        for key in [key for key in self.caches if key not in live]:     # deleted episodes
            self.caches.pop(key).close()
        order = sorted(range(len(self.episodes)), key=lambda j: (abs(j - k), j < k))
        rank = {id(self.episodes[j]): r for r, j in enumerate(order)}
        if k != self._k:
            self._k, self._limit = k, None
        # Over budget: drop the farthest caches (never the current one).
        while self.nbytes() > self.budget and len(self.caches) > 1:
            far = max(self.caches, key=lambda key: rank.get(key, 1 << 30))
            if far == id(self.episodes[k]):
                break
            self.caches.pop(far).close()
            r = rank.get(far, 1 << 30)
            self._limit = r if self._limit is None else min(self._limit, r)
        if not self.preload or self.nbytes() > 0.9 * self.budget:
            return
        cur = id(self.episodes[k])
        if any(c.busy for key, c in self.caches.items() if key != cur):
            return                                      # one preload at a time
        for r, j in enumerate(order):
            if self._limit is not None and r >= self._limit:
                return
            if id(self.episodes[j]) not in self.caches:
                self.get(j)
                return

    def close(self) -> None:
        for c in self.caches.values():
            c.close()


# ------------------------------------------------------------------- drawing
def label(img, text, org, scale=0.7, color=(0, 255, 0), thick=2):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def placeholder(size, text):
    w, h = size
    img = np.full((h, w, 3), 30, np.uint8)
    tw = cv2.getTextSize(text, FONT, 0.8, 2)[0][0]
    label(img, text, ((w - tw) // 2, h // 2), 0.8, (180, 180, 180))
    return img


def view(cache: FrameCache, ep: Episode, cam: str, kind: str, i: int):
    size = ep.tile_size(cam)
    img = cache.get(cam, kind, i)
    if img is None:
        err = cache.errors.get((cam, kind))
        if (cam, kind) not in cache.streams:
            return placeholder(size, "not recorded")
        if err and not cache.done[(cam, kind)]:
            return placeholder(size, "unreadable")
        if (cam, kind) in cache.finished:
            return placeholder(size, f"video ends at frame {cache.done[(cam, kind)]}")
        return placeholder(size, "decoding...")
    name = {"color": "RGB", "ir_left": "IR left", "ir_right": "IR right"}[kind]
    label(img, f"{cam}  {name}", (10, 30))
    ci = ep.cams.index(cam)
    if ci < ep.stale.shape[1] and ep.stale[i, ci]:
        label(img, "STALE", (size[0] - 100, 30), 0.7, (0, 0, 255))
    return img


def hstack(tiles, width=None):
    h = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.zeros((h - t.shape[0], t.shape[1], 3), np.uint8)]) if t.shape[0] < h else t
             for t in tiles]
    row = np.hstack(tiles)
    if width and row.shape[1] < width:
        row = np.hstack([row, np.zeros((h, width - row.shape[1], 3), np.uint8)])
    return row


def compose_views(cache, ep, i, full):
    if full:
        rows = [hstack([view(cache, ep, c, k, i) for k in ("color", "ir_left", "ir_right")], 3 * TILE_W)
                for c in ep.cams]
        return np.vstack(rows)
    inhand = ep.meta.get("inhand_camera", "inhand")
    static = [view(cache, ep, c, "color", i) for c in ep.cams if c != inhand]
    left = hstack(static) if static else np.zeros((360, TILE_W, 3), np.uint8)
    if inhand in ep.cams:
        ih = view(cache, ep, inhand, "color", i)
        return hstack([left, ih])
    return left


def gripper_bar(width, value, width_mm, h=50):
    """As the old inspector: green fill = closed fraction. value: 1 = closed."""
    bar = np.full((h, width, 3), 40, np.uint8)
    if np.isfinite(value):
        v = float(np.clip(value, 0, 1))
        bar[:, : int(width * v)] = (0, int(255 * v), 0)
        txt = f"Gripper: {v:.2f} ({'CLOSED' if v >= 0.5 else 'OPEN'})"
        if np.isfinite(width_mm):
            txt += f"   width {width_mm:.1f} mm"
        col = (255, 255, 255) if v >= 0.5 else (200, 200, 200)
    else:
        txt, col = "Gripper: no robot state", (150, 150, 150)
    cv2.rectangle(bar, (0, 0), (width - 1, h - 1), (100, 100, 100), 2)
    cv2.putText(bar, txt, (10, h - 17), FONT, 0.6, col, 2, cv2.LINE_AA)
    return bar


def bad_bar(width, bad, h=50):
    bar = np.full((h, width, 3), (0, 0, 200) if bad else (40, 40, 40), np.uint8)
    cv2.rectangle(bar, (0, 0), (width - 1, h - 1), (100, 100, 100), 2)
    cv2.putText(bar, "BAD MARKED EPISODE" if bad else "Episode OK", (10, h - 17), FONT, 0.6,
                (255, 255, 255) if bad else (150, 150, 150), 2, cv2.LINE_AA)
    return bar


def progress_bar(width, ep, i, decoded, h=26):
    bar = np.full((h, width, 3), 25, np.uint8)
    n = max(ep.n - 1, 1)
    bar[h - 6:, : int(width * decoded)] = (90, 90, 90)              # decoded so far
    # gripper trace (1 = closed) across the whole episode
    g = ep.gripper
    if np.isfinite(g).any():
        xs = np.linspace(0, width - 1, len(g)).astype(int)
        ys = (h - 8 - np.nan_to_num(np.clip(g, 0, 1)) * (h - 12)).astype(int)
        cv2.polylines(bar, [np.stack([xs, ys], 1).reshape(-1, 1, 2)], False, (0, 200, 0), 1, cv2.LINE_AA)
    x = int(width * i / n)
    cv2.rectangle(bar, (0, h - 6), (x, h - 1), (0, 200, 255), -1)
    cv2.line(bar, (x, 0), (x, h - 1), (255, 255, 255), 2)
    return bar


def render(cache, ep, i, k, n_eps, full, auto, busy, pool=None):
    views = compose_views(cache, ep, i, full)
    W = views.shape[1]
    header = np.zeros((80, W, 3), np.uint8)
    cv2.putText(header, ep.name, (10, 50), FONT, 1.2, (255, 255, 0), 2, cv2.LINE_AA)
    sub = "  |  ".join(x for x in (ep.meta.get("task") or "", ep.meta.get("status", ""),
                                   ep.meta.get("start", "")) if x)
    tw = cv2.getTextSize(sub, FONT, 0.6, 1)[0][0]
    cv2.putText(header, sub, (W - tw - 10, 50), FONT, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    bars = [gripper_bar(W, ep.gripper[i], ep.width_mm[i]), bad_bar(W, ep.bad),
            progress_bar(W, ep, i, cache.progress())]

    info = np.zeros((60, W, 3), np.uint8)
    cv2.putText(info, f"Episode: {k + 1}/{n_eps}" + (f"   ({busy} unfinished, skipped)" if busy else ""),
                (10, 25), FONT, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
    dec = cache.progress()
    t = ep.t[i] if i < len(ep.t) else 0.0
    fi = f"Frame: {i + 1}/{ep.n}   t {t:6.2f} / {ep.t[-1] if ep.n else 0:.2f} s" \
         + ("   PLAY" if auto else "") + ("" if dec >= 1 else f"   decoding {100 * dec:.0f}%") \
         + (f"   preloaded {pool.ready()}/{n_eps} ({pool.nbytes() / 1e9:.1f} GB)" if pool else "")
    cv2.putText(info, fi, (10, 50), FONT, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
    ctl = "Up/Down: Episodes | Left/Right: Frames | [ ]: 1 s | Space: Play | I: RGB/IR | F: Bad | D: Delete | Q: Quit"
    tw = cv2.getTextSize(ctl, FONT, 0.55, 1)[0][0]
    cv2.putText(info, ctl, (max(W - tw - 10, 420), 35), FONT, 0.55, (150, 150, 150), 1, cv2.LINE_AA)
    return np.vstack([header, views] + bars + [info])


# ---------------------------------------------------------------------- main
def run(root: Path, cache_gb: float = 8.0, preload: bool = True):
    paths, busy = find_episodes(root)
    if busy:
        print(f"Skipping {len(busy)} episode(s) without frames.npz (still recording, or the "
              f"recorder was killed before saving): {', '.join(busy)}")
    episodes = []
    for p in paths:
        try:
            ep = Episode(p)
        except Exception as e:
            print(f"Skipping {p.name}: {type(e).__name__}: {e}")
            continue
        if ep.n == 0:
            print(f"Skipping {p.name}: no frames")
            continue
        episodes.append(ep)
    if not episodes:
        print(f"No finished episodes in {root}")
        return
    print(f"{len(episodes)} episode(s) in {root}")

    win = "Episode Viewer"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    # Start on the RGB + IR grid only if there is IR to show (spacemouse recordings have none).
    k, i, auto, full = 0, 0, False, any("ir_left" in f for f in episodes[0].files.values())
    pool = CachePool(episodes, cache_gb * 1e9, preload)
    cache = pool.get(0)
    sized = False
    next_t = time.time()

    def switch(new_k):
        nonlocal k, i, cache
        new_k = max(0, min(len(episodes) - 1, new_k))
        if new_k != k or cache.ep is not episodes[new_k]:
            k, cache = new_k, pool.get(new_k)       # kept, not closed: it may be visited again
            print(f"Episode {k + 1}/{len(episodes)}: {episodes[k].name}")
        i = 0

    while True:
        ep = episodes[k]
        i = max(0, min(i, ep.n - 1))
        pool.tick(k)
        img = render(cache, ep, i, k, len(episodes), full, auto, len(busy), pool if preload else None)
        if not sized:          # fit the first frame to ~90% of a 1080p-or-larger screen
            s = min(1.0, 1000 / img.shape[0])
            cv2.resizeWindow(win, int(img.shape[1] * s), int(img.shape[0] * s))
            sized = True
        cv2.imshow(win, img)

        if auto:
            next_t += 1.0 / ep.fps
            wait = max(1, int(1000 * (next_t - time.time())))
        else:
            # idle: still refresh while decoding so "decoding..." tiles fill in
            wait = 100 if cache.progress() < 1 or pool.working() else 0
        key = cv2.waitKeyEx(wait)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == -1:
            if auto:
                # don't run ahead of the decoder
                if cache.get(ep.cams[0], "color", min(i + 1, ep.n - 1)) is None and i + 1 < ep.n:
                    next_t = time.time()
                    continue
                i += 1
                if i >= ep.n:
                    switch(0 if k == len(episodes) - 1 else k + 1)
            continue
        ch = key & 0xFF if key < 0x10000 else -1
        if key in KEYS["left"]:
            # Left on the first frame wraps to the last, to step back from the end.
            i, auto = (i - 1 if i > 0 else ep.n - 1), False
        elif key in KEYS["right"]:
            i, auto = min(ep.n - 1, i + 1), False
        elif key in KEYS["up"] or ch == ord("p"):
            auto = False
            switch(k - 1)
        elif key in KEYS["down"] or ch == ord("n"):
            auto = False
            switch(k + 1)
        elif ch in (ord("q"), ord("Q"), 27):
            break
        elif ch == ord(" "):
            auto = not auto
            next_t = time.time()
        elif ch in (ord("r"), ord("R")):
            i, auto = 0, False
        elif ch == ord("["):
            i, auto = max(0, i - int(ep.fps)), False
        elif ch == ord("]"):
            i, auto = min(ep.n - 1, i + int(ep.fps)), False
        elif ch in (ord("i"), ord("I")):
            full = not full
            sized = False
        elif ch in (ord("f"), ord("F")):
            ep.set_bad(not ep.bad)
            print(f"{ep.name}: {'marked BAD' if ep.bad else 'bad mark removed'}")
        elif ch in (ord("d"), ord("D")):
            auto = False
            pool.drop(ep)                 # its decoders hold the files open
            trash = root / ".trash"
            trash.mkdir(exist_ok=True)
            dest = trash / ep.name
            if dest.exists():
                dest = trash / f"{ep.name}_{int(time.time())}"
            try:
                shutil.move(str(ep.path), str(dest))
            except Exception as e:
                print(f"Error deleting {ep.name}: {e}")
                cache = pool.get(k)
                continue
            print(f"Deleted '{ep.name}' -> {dest}")
            episodes.pop(k)
            if not episodes:
                print("No more episodes.")
                break
            k = min(k, len(episodes) - 1)
            cache = pool.get(k)
            i = 0
    pool.close()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", help="dataset folder (the recorder's --out); asked for if omitted")
    ap.add_argument("--cache-gb", type=float, default=8.0,
                    help="memory for decoded frames across episodes (default 8 GB)")
    ap.add_argument("--no-preload", dest="preload", action="store_false",
                    help="decode only the episode on screen")
    args = ap.parse_args()
    path = args.path
    while not path:
        path = input("Dataset folder: ").strip().strip("'\"")
    root = Path(path).expanduser()
    if not root.is_dir():
        raise SystemExit(f"Not a folder: {root}")
    run(root.resolve(), args.cache_gb, args.preload)


if __name__ == "__main__":
    main()
