#!/usr/bin/env python3
"""Live camera tuning: preview every camera of config/cameras.yaml, adjust
exposure, gain, white balance and the other image options, and the IR emitter
per camera, and save the result.

    python -m record.tune_cameras                   # config/cameras.yaml

The cameras are opened exactly as the pedal recorder opens them (same
resolution, fps and streams, record/pedal_record.py's Camera and
apply_options), so what you see is what a recording gets. Nothing else may
hold the cameras: stop the recorder, live_ffs_pcd.py, and a robot server that
opened them (start_all.sh without --camera-backend ros --no-cameras).

Per camera, two groups of controls:
    RGB            the colour sensor
    IR             the stereo module (both IR imagers). On a D455 it is a
                   separate sensor with its own gain scale -- gain 16 is 1x
                   there, while 64 is RGB's default -- so it needs its own
                   settings: RGB's would over-expose it. On a D405 colour and IR
                   come off one sensor, so the IR group is greyed out.
Each group:
    Auto exposure  on: that sensor picks exposure and gain itself
    Exposure       us, log slider (type an exact value + Enter in the box);
                   capped at one frame time (1e6 / fps) so fps never drops
    Gain           RGB 0-128, IR 16-248 (16 = 1x)
Image group (the colour sensor; ranges are read from the device, an option the
camera lacks is greyed out):
    Auto white balance   on: the sensor picks the colour temperature, and it can
                         differ per camera and drift. Off: White balance [K] holds.
                         Turning it off starts from what auto had settled on.
    Brightness, Contrast, Saturation, Sharpness, Gamma, Hue, Backlight compensation
    Laser power          D455 dot projector; only matters with the emitter on
Also: which stream to preview (RGB / IR left), the IR emitter (D455s), the
image mean / clipped / black fractions of the previewed stream, and what the
sensors actually report per frame.

Save: type a name, press Save. A bare name goes to config/<name>.yaml -- type
`cameras` to update the rig's one camera config; a path is used as given.
Every other key of the source config (serial, size, calibration, ...) is kept;
only auto_exposure / exposure_us / gain, their ir_* twins, emitter and the image
options change. Every image option the camera has is written with its current
value, so a saved config pins them all. Overwriting an existing file asks first.
"""

from __future__ import annotations

import argparse
import math
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import cv2
import yaml
from PIL import Image, ImageTk

from control.realsense_options import IMAGE_KEYS, image_option_ranges
from record.pedal_record import REPO, Camera, apply_options, has_rgb_sensor, load_config

EXP_MIN_US = 50.0
SLIDER_STEPS = 1000
EXPOSURE_KEYS = ("auto_exposure", "exposure_us", "gain", "ir_auto_exposure", "ir_exposure_us",
                 "ir_gain", "emitter")
SAVED_KEYS = EXPOSURE_KEYS + IMAGE_KEYS
IMAGE_SLIDERS = (("white_balance", "White bal [K]"), ("brightness", "Brightness"),
                 ("contrast", "Contrast"), ("saturation", "Saturation"), ("sharpness", "Sharpness"),
                 ("gamma", "Gamma"), ("hue", "Hue"), ("laser_power", "Laser power"))


class ExposureGroup:
    """Auto checkbox + log exposure slider/entry + gain slider for one sensor."""

    def __init__(self, panel: "CamPanel", parent, row: int, title: str, tag: str,
                 auto, exposure_us, gain, gain_range, width: int):
        self.panel, self.tag = panel, tag
        self.exp_max = panel.exp_max
        self._squelch = False
        f = tk.LabelFrame(parent, text=f" {title} ", padx=4, pady=2)
        f.grid(row=row, column=0, columnspan=3, sticky="we", pady=(4, 0))
        self.frame = f
        self.auto = tk.BooleanVar(value=auto if auto is not None else exposure_us is None)
        self.auto_cb = tk.Checkbutton(f, text="Auto exposure", variable=self.auto, command=self.on_auto)
        self.auto_cb.grid(row=0, column=0, columnspan=3, sticky="w")
        self.note = tk.Label(f, text="", fg="#777", anchor="w")
        self.note.grid(row=0, column=1, columnspan=2, sticky="e")

        tk.Label(f, text="Exposure").grid(row=1, column=0, sticky="w")
        self.exp_slider = tk.Scale(f, from_=0, to=SLIDER_STEPS, orient="horizontal", showvalue=False,
                                   length=width - 170, command=lambda _: self.on_exp_slider())
        self.exp_slider.grid(row=1, column=1, sticky="we")
        self.exp_text = tk.StringVar()
        self.exp_entry = tk.Entry(f, textvariable=self.exp_text, width=9, justify="right")
        self.exp_entry.grid(row=1, column=2, sticky="e")
        self.exp_entry.bind("<Return>", lambda _: self.on_exp_entry())
        self.exp_entry.bind("<FocusOut>", lambda _: self.on_exp_entry())

        tk.Label(f, text="Gain").grid(row=2, column=0, sticky="w")
        self.gain_slider = tk.Scale(f, from_=gain_range[0], to=gain_range[1], orient="horizontal",
                                    length=width - 170, command=lambda _: panel.on_change())
        self.gain_slider.grid(row=2, column=1, columnspan=2, sticky="we")

        self.set_exp(exposure_us if exposure_us is not None else 10000.0)
        self.gain_slider.set(int(gain) if gain is not None else (64 if tag == "rgb" else 16))
        self.enabled = True
        self.sync()

    # log slider <-> us
    def _to_us(self, v) -> float:
        lo, hi = math.log(EXP_MIN_US), math.log(self.exp_max)
        return math.exp(lo + (hi - lo) * float(v) / SLIDER_STEPS)

    def _to_slider(self, us) -> int:
        lo, hi = math.log(EXP_MIN_US), math.log(self.exp_max)
        return round((math.log(max(EXP_MIN_US, min(self.exp_max, us))) - lo) / (hi - lo) * SLIDER_STEPS)

    def set_exp(self, us: float):
        us = max(EXP_MIN_US, min(self.exp_max, us))
        self.exp_us = round(us)
        self._squelch = True
        self.exp_slider.set(self._to_slider(us))
        self._squelch = False
        self.exp_text.set(f"{self.exp_us}")

    def on_exp_slider(self):
        if self._squelch or int(self.exp_slider.get()) == self._to_slider(self.exp_us):
            return                             # no real move (e.g. the callback from set())
        us = self._to_us(self.exp_slider.get())
        self.exp_us = round(us / 10) * 10 if us > 1000 else round(us)
        self.exp_text.set(f"{self.exp_us}")
        self.panel.on_change()

    def on_exp_entry(self):
        try:
            us = float(self.exp_text.get())
        except ValueError:
            self.exp_text.set(f"{self.exp_us}")
            return
        if round(us) != self.exp_us:
            self.set_exp(us)
            self.panel.on_change()

    def on_auto(self):
        if not self.auto.get():
            # Start manual from what this sensor's auto had settled on, so the image does not jump.
            m = self.panel.cam.meta
            us, g = m.get(f"{self.tag}_exposure_us"), m.get(f"{self.tag}_gain")
            if us:
                self.set_exp(float(us))
            if g is not None:
                self.gain_slider.set(int(g))
        self.sync()
        self.panel.on_change()

    def sync(self):
        manual = "normal" if (self.enabled and not self.auto.get()) else "disabled"
        for w in (self.exp_slider, self.gain_slider, self.exp_entry):
            w.configure(state=manual)
        self.auto_cb.configure(state="normal" if self.enabled else "disabled")

    def disable(self, why: str):
        self.enabled = False
        self.note.configure(text=why)
        self.sync()

    def settings(self, prefix: str) -> dict:
        if self.auto.get():
            return {f"{prefix}auto_exposure": True}
        return {f"{prefix}auto_exposure": False, f"{prefix}exposure_us": int(self.exp_us),
                f"{prefix}gain": int(self.gain_slider.get())}


class ImageGroup:
    """White balance and the other image options of the colour sensor, plus the
    laser power. Sliders are dead until the device is open: only it knows which
    options it has and their ranges."""

    def __init__(self, panel: "CamPanel", parent, row: int, cfg, width: int):
        self.panel, self.cfg = panel, cfg
        self.supported: set[str] = set()
        self._loading = False
        f = tk.LabelFrame(parent, text=" Image ", padx=4, pady=2)
        f.grid(row=row, column=0, columnspan=3, sticky="we", pady=(4, 0))
        self.auto_wb = tk.BooleanVar(value=True)
        self.auto_wb_cb = tk.Checkbutton(f, text="Auto white balance", variable=self.auto_wb,
                                         command=self.on_auto_wb, state="disabled")
        self.auto_wb_cb.grid(row=0, column=0, columnspan=2, sticky="w")
        self.backlight = tk.BooleanVar(value=False)
        self.backlight_cb = tk.Checkbutton(f, text="Backlight comp.", variable=self.backlight,
                                           command=panel.on_change, state="disabled")
        self.backlight_cb.grid(row=0, column=1, columnspan=2, sticky="e")
        self.sliders, self.values = {}, {}
        for i, (key, label) in enumerate(IMAGE_SLIDERS):
            tk.Label(f, text=label).grid(row=i + 1, column=0, sticky="w")
            s = tk.Scale(f, from_=0, to=100, orient="horizontal", showvalue=False, length=width - 190,
                         state="disabled", command=lambda _, k=key: self.on_slider(k))
            s.grid(row=i + 1, column=1, sticky="we")
            v = tk.Label(f, text="", width=6, anchor="e")
            v.grid(row=i + 1, column=2, sticky="e")
            self.sliders[key], self.values[key] = s, v

    def on_device(self, dev):
        """Take ranges from the device; start each control at the config's value
        when it has one, otherwise at what the device is set to now."""
        ranges = image_option_ranges(dev)
        self.supported = set(ranges)
        self._loading = True
        for key, s in self.sliders.items():
            r = ranges.get(key)
            if r is None:
                self.values[key].configure(text="n/a")
                continue
            s.configure(state="normal", from_=r["min"], to=r["max"], resolution=r["step"])
            given = getattr(self.cfg, key)
            s.set(given if given is not None else r["value"])
            self.values[key].configure(text=f"{int(s.get())}")
        c = self.cfg
        if "auto_white_balance" in ranges:
            given = c.auto_white_balance if c.auto_white_balance is not None else (
                False if c.white_balance is not None else None)
            self.auto_wb.set(bool(ranges["auto_white_balance"]["value"]) if given is None else bool(given))
        if "backlight_compensation" in ranges:
            given = c.backlight_compensation
            self.backlight.set(bool(ranges["backlight_compensation"]["value"] if given is None else given))
        self._loading = False
        self.sync()

    def on_slider(self, key):
        self.values[key].configure(text=f"{int(float(self.sliders[key].get()))}")
        if not self._loading:
            self.panel.on_change()

    def on_auto_wb(self):
        if not self.auto_wb.get() and self.panel.cam.device is not None:
            # Start manual from the temperature auto had settled on, so the colour does not jump.
            r = image_option_ranges(self.panel.cam.device).get("white_balance")
            if r:
                self.sliders["white_balance"].configure(state="normal")
                self._loading = True
                self.sliders["white_balance"].set(r["value"])
                self._loading = False
        self.sync()
        self.panel.on_change()

    def sync(self):
        has = lambda k: "normal" if k in self.supported else "disabled"
        self.auto_wb_cb.configure(state=has("auto_white_balance"))
        self.backlight_cb.configure(state=has("backlight_compensation"))
        for key, s in self.sliders.items():
            on = key in self.supported and not (key == "white_balance" and self.auto_wb.get()
                                                and "auto_white_balance" in self.supported)
            s.configure(state="normal" if on else "disabled")

    def settings(self) -> dict:
        """Every option this camera has, at its current value. Empty until the device is open."""
        s = {}
        if "auto_white_balance" in self.supported:
            s["auto_white_balance"] = bool(self.auto_wb.get())
        for key, slider in self.sliders.items():
            if key in self.supported and not (key == "white_balance" and s.get("auto_white_balance")):
                s[key] = int(float(slider.get()))
        if "backlight_compensation" in self.supported:
            s["backlight_compensation"] = bool(self.backlight.get())
        return {k: s[k] for k in IMAGE_KEYS if k in s}


class CamPanel:
    def __init__(self, app: "App", parent, cam: Camera, col: int, preview_w: int):
        self.app, self.cam, self.cfg = app, cam, cam.cfg
        c = self.cfg
        self.preview_w = preview_w
        self.preview_h = round(preview_w * c.height / c.width)
        self.exp_max = 1e6 / c.fps
        self._pending = None
        self._last_seq = -1
        self.separate_ir: bool | None = None   # known once the device is open

        f = tk.LabelFrame(parent, text=f" {c.name}   ({c.serial}, {c.width}x{c.height} @ {c.fps}) ",
                          padx=6, pady=4)
        f.grid(row=0, column=col, sticky="n", padx=4, pady=4)
        self.img = tk.Label(f, width=preview_w, height=self.preview_h, bg="#222")
        self.img.grid(row=0, column=0, columnspan=3)
        self.stats = tk.Label(f, text="waiting for frames ...", font=("TkFixedFont", 9), anchor="w")
        self.stats.grid(row=1, column=0, columnspan=3, sticky="we")

        self.view = tk.StringVar(value="rgb")
        vf = tk.Frame(f)
        vf.grid(row=2, column=0, columnspan=3, sticky="w")
        tk.Label(vf, text="Preview:").pack(side="left")
        tk.Radiobutton(vf, text="RGB", variable=self.view, value="rgb").pack(side="left")
        tk.Radiobutton(vf, text="IR left", variable=self.view, value="ir",
                       state="normal" if c.ir else "disabled").pack(side="left")

        self.rgb = ExposureGroup(self, f, 3, "RGB sensor", "rgb", c.auto_exposure, c.exposure_us,
                                 c.gain, (0, 128), preview_w)
        ir_given = any(v is not None for v in (c.ir_auto_exposure, c.ir_exposure_us, c.ir_gain))
        # No ir_* in the source: start the IR on auto (what looked right), not on RGB's numbers.
        self.ir = ExposureGroup(self, f, 4, "IR sensor (stereo module)", "ir",
                                c.ir_auto_exposure if ir_given else True, c.ir_exposure_us,
                                c.ir_gain, (16, 248), preview_w)
        if not c.ir:
            self.ir.disable("IR not streamed")

        self.emitter = tk.BooleanVar(value=bool(c.emitter))
        self.emitter_cb = tk.Checkbutton(f, text="IR emitter (dot projector)", variable=self.emitter,
                                         command=self.on_change)
        self.emitter_cb.grid(row=5, column=0, columnspan=3, sticky="w")

        self.image = ImageGroup(self, f, 6, c, preview_w)

        self.readout = tk.Label(f, text="", font=("TkFixedFont", 9), anchor="w", justify="left")
        self.readout.grid(row=7, column=0, columnspan=3, sticky="we")
        self.baseline = self.settings()        # what the source / last save holds
        if not ir_given and c.ir:
            self.on_change()                   # put the IR on auto now, as shown

    def settings(self) -> dict:
        s = self.rgb.settings("")
        if self.separate_ir is not False and self.ir.enabled:
            s |= self.ir.settings("ir_")
        s["emitter"] = bool(self.emitter.get())
        return s | self.image.settings()

    def on_change(self):
        """Debounced: sliders fire on every pixel of a drag."""
        if self._pending is not None:
            self.app.root.after_cancel(self._pending)
        self._pending = self.app.root.after(120, self.apply)

    def apply(self):
        self._pending = None
        s, c = self.settings(), self.cfg
        c.auto_exposure = s["auto_exposure"]
        c.exposure_us = s.get("exposure_us", c.exposure_us)
        c.gain = s.get("gain", c.gain)
        if "ir_auto_exposure" in s:
            c.ir_auto_exposure = s["ir_auto_exposure"]
            c.ir_exposure_us = s.get("ir_exposure_us", c.ir_exposure_us)
            c.ir_gain = s.get("ir_gain", c.ir_gain)
        else:
            c.ir_auto_exposure = c.ir_exposure_us = c.ir_gain = None
        c.emitter = s["emitter"]
        for k in IMAGE_KEYS:
            if k in s:
                setattr(c, k, s[k])
            elif k == "white_balance" and s.get("auto_white_balance"):
                c.white_balance = None         # auto owns the temperature
        # c is cam.cfg itself, so a camera that reopens keeps these too.
        if self.cam.device is not None:
            try:
                apply_options(self.cam.device, c)
            except Exception as e:
                self.app.status(f"{c.name}: {e}")

    def _on_device(self, dev):
        import pyrealsense2 as rs

        has_emitter = any(s.supports(rs.option.emitter_enabled) for s in dev.query_sensors())
        self.emitter_cb.configure(state="normal" if has_emitter else "disabled",
                                  text="IR emitter (dot projector)" if has_emitter
                                  else "IR emitter (none on this camera)")
        self.separate_ir = has_rgb_sensor(dev)
        if not self.separate_ir:
            self.ir.disable("one sensor: set by RGB")
            for k in ("ir_auto_exposure", "ir_exposure_us", "ir_gain"):
                self.baseline.pop(k, None)
        self.image.on_device(dev)
        # Values read off the device are where it already was, not an edit.
        self.baseline |= self.image.settings()
        self.apply()

    def refresh(self):
        cam = self.cam
        if self.separate_ir is None and cam.device is not None:
            self._on_device(cam.device)
        s = cam.latest
        if s is None or s.seq == self._last_seq:
            if cam.error and s is None:
                self.stats.configure(text=cam.error[:80])
            return
        self._last_seq = s.seq
        src = s.ir_left if self.view.get() == "ir" and s.ir_left is not None else s.color
        small = cv2.resize(src, (self.preview_w, self.preview_h), interpolation=cv2.INTER_AREA)
        gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        self.stats.configure(text=f"{'IR left' if src is s.ir_left else 'RGB':7}  mean {gray.mean():5.1f}"
                                  f"   clipped {100 * (gray >= 250).mean():4.1f}%   black {100 * (gray <= 5).mean():4.1f}%")
        self._photo = ImageTk.PhotoImage(Image.fromarray(small))   # keep a reference
        self.img.configure(image=self._photo, width=self.preview_w, height=self.preview_h)
        m = cam.meta

        def fmt(tag):
            us, g, a = m.get(f"{tag}_exposure_us"), m.get(f"{tag}_gain"), m.get(f"{tag}_auto")
            e = f"{us / 1000:6.2f} ms" if us else "   ?    "
            return f"{tag.upper():3} {e}  gain {'?' if g is None else int(g):>3}{'  (auto)' if a else ''}"
        self.readout.configure(text="sensors: " + fmt("rgb") + ("\n         " + fmt("ir") if self.cfg.ir else ""))


class App:
    def __init__(self, args):
        self.source = Path(args.config)
        self.cams = [Camera(c).start() for c in load_config(self.source)]

        self.root = tk.Tk()
        self.root.title(f"Camera tuning  -  {self.source.name}")
        n = len(self.cams)
        preview_w = int(min(args.preview_width, (self.root.winfo_screenwidth() - 40) / n - 30))
        top = tk.Frame(self.root)
        top.pack(side="top")
        self.panels = [CamPanel(self, top, c, i, preview_w) for i, c in enumerate(self.cams)]

        bar = tk.Frame(self.root, pady=6)
        bar.pack(side="bottom", fill="x")
        tk.Label(bar, text="Save as:").pack(side="left", padx=(10, 4))
        self.name = tk.StringVar()
        self.name.trace_add("write", lambda *_: self._sync_save())
        entry = tk.Entry(bar, textvariable=self.name, width=34)
        entry.pack(side="left")
        entry.bind("<Return>", lambda _: self.save())
        self.save_btn = tk.Button(bar, text="Save", command=self.save, state="disabled", width=8)
        self.save_btn.pack(side="left", padx=6)
        self.target = tk.Label(bar, text="", fg="#555")
        self.target.pack(side="left")
        self.msg = tk.Label(bar, text=f"source: {self.source}", fg="#555")
        self.msg.pack(side="right", padx=10)
        self._sync_save()

        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.root.bind("<Escape>", lambda _: self.quit())
        self.tick()

    def status(self, text):
        self.msg.configure(text=text)

    def target_path(self) -> Path | None:
        name = self.name.get().strip()
        if not name:
            return None
        p = Path(name).expanduser()
        if p.suffix not in (".yaml", ".yml"):
            p = p.with_name(p.name + ".yaml")
        if len(p.parts) == 1:                  # bare name -> config/<name>.yaml
            p = REPO / "config" / p
        return p

    def _sync_save(self):
        p = self.target_path()
        self.save_btn.configure(state="normal" if p else "disabled")
        self.target.configure(text=f"-> {p}" if p else "(type a name to save)")

    def save(self):
        p = self.target_path()
        if p is None:
            self.status("type a name first")
            return
        for panel in self.panels:              # flush any debounced change
            if panel._pending is not None:
                self.root.after_cancel(panel._pending)
                panel.apply()
        if p.exists() and not messagebox.askyesno("Overwrite?", f"{p} exists. Overwrite it?"):
            return
        data = yaml.safe_load(self.source.read_text()) or {}
        for panel in self.panels:
            entry = data.setdefault("cameras", {}).setdefault(panel.cfg.name, {})
            for k in SAVED_KEYS:
                entry.pop(k, None)
            entry.update(panel.settings())
        header = (f"# Saved by record/tune_cameras.py on {time.strftime('%Y-%m-%d %H:%M')},\n"
                  f"# starting from {self.source}. Only exposure / gain (RGB and ir_*), emitter\n"
                  f"# and the image options (white balance, brightness, ...) were set here; the\n"
                  f"# source file's comments are not carried over.\n\n")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp")
        tmp.write_text(header + yaml.safe_dump(data, sort_keys=False, default_flow_style=False))
        tmp.replace(p)
        for panel in self.panels:
            panel.baseline = panel.settings()
        self.status(f"saved {p}")
        print(f"Saved {p}")
        for panel in self.panels:
            print(f"  {panel.cfg.name}: {panel.settings()}")

    def tick(self):
        for panel in self.panels:
            panel.refresh()
        self.root.after(60, self.tick)

    def quit(self):
        dirty = any(panel.settings() != panel.baseline for panel in self.panels)
        if dirty and not messagebox.askyesno("Quit?", "Settings changed since the last save. Quit anyway?"):
            return
        self.root.destroy()

    def run(self):
        try:
            self.root.mainloop()
        finally:
            for c in self.cams:
                c.stop()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "config" / "cameras.yaml"),
                    help="camera config to start from (default: config/cameras.yaml)")
    ap.add_argument("--preview-width", type=int, default=520, help="max preview width per camera [px]")
    args = ap.parse_args(argv)
    App(args).run()


if __name__ == "__main__":
    main()
