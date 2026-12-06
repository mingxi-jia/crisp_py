"""Plot a CSV written by deploy/debug_teleop_log.py.

    python -m deploy.debug_teleop_plot                 # newest log in logs/debug_teleop/
    python -m deploy.debug_teleop_plot path/to/log.csv
    python -m deploy.debug_teleop_plot --show          # also open a zoomable window
    python -m deploy.debug_teleop_plot --t0 12 --t1 20 # only that time window [s]
    python -m deploy.debug_teleop_plot --live-vis      # follow a log being written

--live-vis tails the CSV while deploy.debug_teleop_log is running and shows a
rolling window (default 10 s) of commanded vs measured x/y/z plus the error
on each axis, translation and rotation. Press 'i' in the plot window to clear
it and start a fresh window from now. It runs as its own process so drawing
never slows the control loop; `python -m deploy.debug_teleop_log --live-vis`
starts it for you.

Writes <log>.png next to the CSV. Panels share the time axis:

    x / y / z        commanded target vs measured fingertip position,
                     absolute in the robot base frame [mm]
    position error   |commanded - measured|
    rotation error   angle between commanded and measured orientation
    stick            spacemouse reading after the deadzone (translation, rotation)
    joints           measured joint angles, relative to the first sample

Grey bands mark ticks where the spacemouse was being pushed. Anything that
moves OUTSIDE a grey band moved with hands off: if the commanded line is flat
there while the measured one is not, it is the controller or the arm, not the
teleop logic. Joints moving while x/y/z stay flat is elbow (nullspace) sway.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

LOG_DIR = Path("logs/debug_teleop")

# Categorical slots, fixed order (colour follows the entity, never its rank).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6")
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BAND = "#ecebe6"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="?", default=None,
                   help=f"log to plot (default: newest in {LOG_DIR}/)")
    p.add_argument("--out", default=None, help="PNG path (default: <csv>.png)")
    p.add_argument("--show", action="store_true",
                   help="open an interactive window after saving")
    p.add_argument("--t0", type=float, default=None, help="window start [s]")
    p.add_argument("--t1", type=float, default=None, help="window end [s]")
    p.add_argument("--live-vis", action="store_true",
                   help="follow the CSV live in a rolling window; 'i' clears it")
    p.add_argument("--window", type=float, default=10.0,
                   help="--live-vis: seconds of history shown")
    p.add_argument("--fps", type=float, default=15.0,
                   help="--live-vis: redraw rate")
    return p.parse_args()


def newest_log() -> Path:
    logs = sorted(LOG_DIR.glob("*.csv"), key=lambda f: f.stat().st_mtime)
    if not logs:
        raise SystemExit(f"no CSV in {LOG_DIR}/; run deploy.debug_teleop_log "
                         "first or pass a path")
    return logs[-1]


def active_spans(t, idle):
    """(start, end) times of each run of hands-on ticks."""
    spans, start = [], None
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    for ti, is_idle in zip(t, idle):
        if not is_idle and start is None:
            start = ti
        elif is_idle and start is not None:
            spans.append((start, ti))
            start = None
    if start is not None:
        spans.append((start, t[-1] + dt))
    return spans


def style(ax, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def legend(ax, ncol):
    leg = ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), ncol=ncol,
                    fontsize=8, frameon=False, handlelength=1.4,
                    borderaxespad=0.0, columnspacing=1.0)
    for text in leg.get_texts():
        text.set_color(INK_2)


def plot(df, title):
    import matplotlib.pyplot as plt

    t = df["t"].to_numpy()
    spans = active_spans(t, df["idle"].to_numpy().astype(bool))

    heights = [1.0, 1.0, 1.0, 0.8, 0.8, 0.8, 0.8, 1.2]
    fig, axes = plt.subplots(len(heights), 1, sharex=True,
                             figsize=(13, 13), facecolor=SURFACE,
                             gridspec_kw={"height_ratios": heights, "hspace": 0.22})

    # Commanded vs measured, one axis per coordinate: absolute fingertip
    # position in the robot base frame.
    for ax, axis in zip(axes[:3], "xyz"):
        ax.plot(t, 1e3 * df[f"cmd_{axis}"], color=BLUE, linewidth=1.6,
                label="commanded")
        ax.plot(t, 1e3 * df[f"meas_{axis}"], color=ORANGE, linewidth=1.6,
                label="measured")
        style(ax, f"{axis} [mm]")
    legend(axes[0], 1)

    axes[3].plot(t, df["pos_err_mm"], color=INK_2, linewidth=1.4)
    style(axes[3], "pos error [mm]")
    axes[3].set_ylim(bottom=0)

    axes[4].plot(t, df["rot_err_deg"], color=INK_2, linewidth=1.4)
    style(axes[4], "rot error [deg]")
    axes[4].set_ylim(bottom=0)

    for ax, names, label in ((axes[5], ("x", "y", "z"), "stick translation"),
                             (axes[6], ("roll", "pitch", "yaw"), "stick rotation")):
        for name, color in zip(names, (BLUE, ORANGE, AQUA)):
            ax.plot(t, df[f"motion_{name}"], color=color, linewidth=1.4, label=name)
        style(ax, label)
        ax.set_ylim(-1.05, 1.05)
        legend(ax, 1)

    for i, color in enumerate((BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET), 1):
        q = df[f"meas_q{i}"]
        axes[7].plot(t, np.degrees(q - q.iloc[0]), color=color, linewidth=1.4,
                     label=f"joint {i}")
    style(axes[7], "joint change [deg]")
    legend(axes[7], 1)

    for ax in axes:
        for start, end in spans:
            ax.axvspan(start, end, color=BAND, linewidth=0, zorder=0)
        ax.margins(x=0)
    axes[-1].set_xlabel("time [s]   (grey band = spacemouse being pushed)",
                        color=INK_2, fontsize=9)
    fig.suptitle(title, color=INK, fontsize=11, x=0.065, ha="left", y=0.995)
    fig.subplots_adjust(left=0.065, right=0.885, top=0.965, bottom=0.045)
    return fig


class LiveTail:
    """Incrementally read rows appended to a debug_teleop_log CSV."""

    COLS = (["t"] + [f"{k}_{a}" for k in ("cmd", "meas")
                     for a in ("x", "y", "z", "qx", "qy", "qz", "qw")])

    def __init__(self, path: Path):
        self.file = open(path, "r", newline="")
        self.index = None        # column positions, known once the header is in
        self.partial = ""        # a row the writer has not finished yet

    def read(self) -> np.ndarray:
        """New complete rows as an (n, 15) array: t, cmd pose, meas pose."""
        chunk = self.partial + self.file.read()
        lines = chunk.split("\n")
        self.partial = lines.pop()          # "" when the chunk ended on a newline
        rows = []
        for line in lines:
            fields = line.rstrip("\r").split(",")
            if self.index is None:
                self.index = [fields.index(c) for c in self.COLS]
                continue
            try:
                rows.append([float(fields[i]) for i in self.index])
            except (ValueError, IndexError):
                continue                    # torn or malformed row; skip it
        return np.array(rows, dtype=np.float64).reshape(-1, len(self.COLS))


def axis_errors(data):
    """Per-axis error of an (n, 15) LiveTail block.

    Returns (pos_err_mm, rot_err_deg), each (n, 3): commanded minus measured
    position, and the rotation vector taking measured to commanded, both
    expressed along the robot base axes.
    """
    from scipy.spatial.transform import Rotation as R

    pos = 1e3 * (data[:, 1:4] - data[:, 8:11])
    if len(data) == 0:
        return pos, np.zeros((0, 3))
    rot = np.degrees((R.from_quat(data[:, 4:8])
                      * R.from_quat(data[:, 11:15]).inv()).as_rotvec())
    return pos, rot


def padded(lo, hi, min_span):
    """y-limits around [lo, hi], never tighter than min_span."""
    span = max(hi - lo, min_span)
    mid = 0.5 * (lo + hi)
    return mid - 0.6 * span, mid + 0.6 * span


def live(path: Path, window: float, fps: float):
    """Follow ``path`` in a rolling ``window``-second view until closed."""
    import matplotlib.pyplot as plt

    # Matplotlib binds bare keys (r = reset view, q = close, ...). Teleop's
    # own key listener is global, so drop the bindings rather than have one
    # keypress mean two things.
    for key in list(plt.rcParams):
        if key.startswith("keymap."):
            plt.rcParams[key] = []

    tail = LiveTail(path)
    data = np.zeros((0, len(LiveTail.COLS)))
    state = {"data": data, "t_clear": -np.inf}

    heights = [1.0, 1.0, 1.0, 1.1, 1.1]
    fig, axes = plt.subplots(len(heights), 1, sharex=True, figsize=(11, 10),
                             facecolor=SURFACE,
                             gridspec_kw={"height_ratios": heights, "hspace": 0.22})
    pose_lines = []
    for ax, axis in zip(axes[:3], "xyz"):
        cmd, = ax.plot([], [], color=BLUE, linewidth=1.6, label="commanded")
        meas, = ax.plot([], [], color=ORANGE, linewidth=1.6, label="measured")
        pose_lines.append((cmd, meas))
        style(ax, f"{axis} [mm]")
    legend(axes[0], 1)

    err_lines = []
    for ax, names, label in ((axes[3], ("x", "y", "z"), "pos error [mm]"),
                             (axes[4], ("rx", "ry", "rz"), "rot error [deg]")):
        ax.axhline(0.0, color=INK_2, linewidth=0.8)
        err_lines.append([ax.plot([], [], color=c, linewidth=1.4, label=n)[0]
                          for n, c in zip(names, (BLUE, ORANGE, AQUA))])
        style(ax, label)
        legend(ax, 1)
    # Current value of each error, as text: the number you actually want live.
    readouts = [ax.text(1.005, 0.02, "", transform=ax.transAxes, fontsize=8,
                        color=INK_2, va="bottom", ha="left", family="monospace")
                for ax in axes[3:]]

    axes[-1].set_xlabel("time [s]   (error = commanded - measured, base frame)",
                        color=INK_2, fontsize=9)
    fig.suptitle(f"Teleop live   {path.name}   last {window:.0f} s   "
                 "press i to clear", color=INK, fontsize=11, x=0.075, ha="left",
                 y=0.995)
    fig.subplots_adjust(left=0.075, right=0.87, top=0.96, bottom=0.055)

    def on_key(event):
        if event.key == "i" and len(state["data"]):
            state["t_clear"] = state["data"][-1, 0]
            state["data"] = state["data"][:0]

    def update(_frame=None):
        new = tail.read()
        new = new[new[:, 0] > state["t_clear"]]
        d = np.vstack([state["data"], new])
        if len(d):
            d = d[d[:, 0] >= d[-1, 0] - window]
        state["data"] = d
        if len(d) == 0:
            for line in [l for pair in pose_lines for l in pair] + sum(err_lines, []):
                line.set_data([], [])
            for text in readouts:
                text.set_text("")
            fig.canvas.draw_idle()
            return

        t = d[:, 0]
        for i, (ax, (cmd, meas)) in enumerate(zip(axes[:3], pose_lines)):
            c, m = 1e3 * d[:, 1 + i], 1e3 * d[:, 8 + i]
            cmd.set_data(t, c)
            meas.set_data(t, m)
            ax.set_ylim(*padded(min(c.min(), m.min()), max(c.max(), m.max()), 10.0))
        pos, rot = axis_errors(d)
        for ax, lines, err, floor, text, unit in (
                (axes[3], err_lines[0], pos, 5.0, readouts[0], "mm"),
                (axes[4], err_lines[1], rot, 2.0, readouts[1], "deg")):
            for k, line in enumerate(lines):
                line.set_data(t, err[:, k])
            reach = max(float(np.abs(err).max()), floor)
            ax.set_ylim(-1.15 * reach, 1.15 * reach)
            text.set_text("now\n" + "\n".join(
                f"{line.get_label():>2} {v:+7.2f}" for line, v in zip(lines, err[-1]))
                + f"\n|e| {np.linalg.norm(err[-1]):6.2f} {unit}")
        # Fixed-width window: fills from the left, then scrolls.
        end = max(t[-1], t[0] + window)
        axes[-1].set_xlim(end - window, end)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)
    timer = fig.canvas.new_timer(interval=int(1000 / max(fps, 1.0)))
    timer.add_callback(update)
    timer.start()
    plt.show()
    return fig, update, on_key, state


def main():
    args = parse_args()
    if args.live_vis:
        path = Path(args.csv) if args.csv else newest_log()
        print(f"following {path}  (press i in the window to clear, close it to quit)")
        live(path, args.window, args.fps)
        return
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(args.csv) if args.csv else newest_log()
    df = pd.read_csv(path)
    if args.t0 is not None:
        df = df[df["t"] >= args.t0]
    if args.t1 is not None:
        df = df[df["t"] <= args.t1]
    if df.empty:
        raise SystemExit(f"{path}: no samples in the requested window")
    df = df.reset_index(drop=True)

    idle = df["idle"].astype(bool)
    title = (f"Teleop: commanded vs measured   {path.name}   "
             f"{len(df)} samples, {df['t'].iloc[-1] - df['t'].iloc[0]:.1f} s, "
             f"{100 * idle.mean():.0f}% hands-off")
    fig = plot(df, title)

    out = Path(args.out) if args.out else path.with_suffix(".png")
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(f"wrote {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
