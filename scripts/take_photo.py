#!/usr/bin/env python3
"""Take full-resolution photos from a RealSense camera, with a small GUI.

Asks the camera for its largest colour mode, ignoring frame rate: of the modes
tied on pixel count it takes the slowest, which uses the least USB bandwidth
and leaves auto-exposure the most room in dim light. The D455 tops out at
1280x800. Photos are lossless PNGs named <camera>_<date>_<time>.png.

    python scripts/take_photo.py [--camera agentview] [--dir ~/Pictures/robot]

Space or the button takes a photo of the frame currently in the preview.

Camera parameters
-----------------
The panel on the right changes the camera live. "Save photo parameters" stores
them per camera in config/photo_camera_params.yaml, and they load whenever that
camera is opened here. A camera with no saved entry starts on auto-exposure,
because a still scene wants the cleanest image, not the short exposure and high
gain teleop uses. That file belongs to this tool alone: nothing in the robot
stack reads it, and config/cameras.yaml is not touched.

The camera keeps option values after a stream stops, and robot_server only sets
exposure and gain, so a contrast or gamma change left behind would silently
alter the images a policy sees. The camera's settings are therefore put back as
they were found when this tool closes or switches camera. A hard kill (SIGKILL)
skips that, and reopening here would then treat the changed values as the ones
to restore, so replug the camera instead.

Standalone: it talks to the camera directly and needs no ROS or robot server.
A camera can only be opened by one process, so stop robot_server first, then
press Reconnect if this was already open. config/cameras.yaml only supplies
friendly names; without those files cameras are named by model and serial.
"""

import argparse
import datetime as dt
import math
import os
import signal
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import numpy as np
import pyrealsense2 as rs
import yaml
from PIL import Image, ImageTk

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
PARAMS_PATH = CONFIG_DIR / "photo_camera_params.yaml"
PARAMS_HEADER = ("# Photo camera parameters, per camera. Written by scripts/take_photo.py and\n"
                 "# read only by it; the robot stack's settings are in config/cameras.yaml.\n"
                 "# Values are in the camera's own units, see the labels in the tool.\n")
DEFAULT_DIR = Path.home() / "Pictures" / "robot_photos"
DEFAULT_CAMERA = "agentview"
FRAME_TIMEOUT_MS = 5000
STALE_AFTER_S = 2.0            # refuse to save a frame older than this
POLL_MS = 50

# Controls shown in the panel, in the order they are applied: an auto mode has
# to be off before the camera honours the manual values that depend on it.
TOGGLES = {
    "enable_auto_exposure": "Auto exposure",
    "enable_auto_white_balance": "Auto white balance",
    "backlight_compensation": "Backlight compensation",
}
SLIDERS = {
    "exposure": "Exposure",
    "gain": "Gain",
    "white_balance": "White balance (K)",
    "brightness": "Brightness",
    "contrast": "Contrast",
    "gamma": "Gamma",
    "saturation": "Saturation",
    "sharpness": "Sharpness",
    "hue": "Hue",
    "power_line_frequency": "Mains filter (0 off, 1 50 Hz,\n2 60 Hz, 3 auto)",
}
OPTION_ORDER = (*TOGGLES, *SLIDERS)
# Manual values the camera ignores while the auto mode they depend on is on.
DEPENDS_ON = {
    "exposure": "enable_auto_exposure",
    "gain": "enable_auto_exposure",
    "white_balance": "enable_auto_white_balance",
}


def active_params(values: dict) -> dict:
    """Drop manual values that an enabled auto mode would override, in apply order."""
    return {key: values[key] for key in OPTION_ORDER
            if key in values and not values.get(DEPENDS_ON.get(key))}


def snap(value: float, low: float, high: float, step: float) -> int:
    """Clamp to the option's range and round to its step. All of these are integers."""
    value = max(low, min(high, float(value)))
    if step > 0:
        value = low + round((value - low) / step) * step
    return int(round(min(high, value)))


def load_all_params(path: Path | None = None) -> dict:
    """Every camera's saved parameters. Malformed files raise rather than read as empty,
    so that a save cannot overwrite them."""
    path = path or PARAMS_PATH
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise ValueError(f"{path} is not a mapping of camera name to parameters")
    return data


def save_camera_params(name: str, params: dict, path: Path | None = None) -> Path:
    """Store one camera's parameters, keeping the other cameras' entries."""
    path = path or PARAMS_PATH
    data = load_all_params(path)
    data[name] = params
    tmp = path.with_suffix(".yaml.tmp")
    try:
        tmp.write_text(PARAMS_HEADER + yaml.safe_dump(data, sort_keys=False))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def camera_roles() -> dict[str, str]:
    """{serial: role} from config/cameras.yaml; empty if unavailable."""
    roles = {}
    try:
        path = CONFIG_DIR / "cameras.yaml"
        for name, cfg in (yaml.safe_load(path.read_text()).get("cameras") or {}).items():
            roles[str(cfg["serial"])] = name
    except Exception as e:
        print(f"[take_photo] camera names unavailable: {e}")
    return roles


def list_cameras() -> dict[str, str]:
    """{name: serial} of the connected RealSense devices."""
    roles = camera_roles()
    cameras = {}
    for dev in rs.context().query_devices():
        serial = dev.get_info(rs.camera_info.serial_number)
        model = dev.get_info(rs.camera_info.name).replace("Intel RealSense ", "")
        cameras[roles.get(serial, f"{model}_{serial}")] = serial
    return cameras


def best_mode(modes) -> tuple[int, int, int]:
    """(width, height, fps) with the most pixels, then the lowest fps."""
    return max(modes, key=lambda m: (m[0] * m[1], -m[2]))


def colour_sensor(device):
    """The sensor producing colour: 'RGB Camera' on a D455, the stereo module on a D405."""
    for sensor in device.query_sensors():
        if any(p.stream_type() == rs.stream.color for p in sensor.get_stream_profiles()):
            return sensor
    raise RuntimeError("camera has no colour sensor")


def colour_modes(serial: str) -> set[tuple[int, int, int]]:
    """Every rgb8 mode the device offers over its current USB link."""
    for dev in rs.context().query_devices():
        if dev.get_info(rs.camera_info.serial_number) != serial:
            continue
        modes = set()
        for p in colour_sensor(dev).get_stream_profiles():
            if p.stream_type() == rs.stream.color and p.format() == rs.format.rgb8:
                v = p.as_video_stream_profile()
                modes.add((v.width(), v.height(), p.fps()))
        return modes
    raise RuntimeError(f"camera {serial} is not connected")


class Camera:
    """One camera streaming on a background thread; holds the latest frame.

    All SDK calls happen on that thread. Option changes queue up and apply
    between frames, so dragging a slider cannot stall the GUI on USB transfers,
    and only the newest value of each option is ever sent.
    """

    def __init__(self, serial: str, params: dict):
        self.serial = serial
        self.mode = None
        self.error = None
        self.ranges = None      # {key: (min, max, step, default)} once open
        self._frame = None      # (id, monotonic time, rgb array)
        self._values = None
        self._pending = dict(params)
        self._busy = True       # a change is queued or being applied
        self._option_error = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # -- called from the GUI thread ---------------------------------------
    def latest(self):
        with self._lock:
            return self._frame

    def set_options(self, values: dict):
        with self._lock:
            self._pending.update(values)
            self._busy = True

    def settled_values(self):
        """Values read back from the camera, or None while changes are in flight."""
        with self._lock:
            return None if self._busy else self._values

    def pop_option_error(self):
        with self._lock:
            error, self._option_error = self._option_error, None
            return error

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=FRAME_TIMEOUT_MS / 1000 + 2)

    # -- camera thread ----------------------------------------------------
    def _read_options(self, sensor, options) -> dict:
        return {key: int(round(sensor.get_option(opt))) for key, opt in options.items()}

    def _apply(self, sensor, options, values) -> list[str]:
        """Set options in dependency order; returns a message per failure."""
        errors = []
        for key, value in active_params(values).items():
            if key not in options:
                errors.append(f"{key}: not supported by this camera")
                continue
            try:
                low, high, step, _ = self.ranges[key]
                sensor.set_option(options[key], snap(value, low, high, step))
            except Exception as e:
                errors.append(f"{key}: {e}")
        return errors

    def _apply_pending(self, sensor, options):
        with self._lock:
            pending, self._pending = self._pending, {}
        errors = self._apply(sensor, options, pending)
        values = self._read_options(sensor, options)
        with self._lock:
            self._values = values
            self._busy = bool(self._pending)
            if errors:
                self._option_error = "; ".join(errors)

    def _run(self):
        pipe = rs.pipeline()
        started = False
        sensor = options = original = None
        try:
            width, height, fps = self.mode = best_mode(colour_modes(self.serial))
            cfg = rs.config()
            cfg.enable_device(self.serial)
            cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
            profile = pipe.start(cfg)
            started = True

            sensor = colour_sensor(profile.get_device())
            options = {key: getattr(rs.option, key) for key in OPTION_ORDER
                       if sensor.supports(getattr(rs.option, key))}
            ranges = {}
            for key, opt in options.items():
                rng = sensor.get_option_range(opt)
                ranges[key] = (rng.min, rng.max, rng.step, rng.default)
            self.ranges = ranges
            original = self._read_options(sensor, options)

            frame_id = 0
            while not self._stop.is_set():
                if self._busy:
                    self._apply_pending(sensor, options)
                frames = pipe.wait_for_frames(FRAME_TIMEOUT_MS)
                # Copy: the SDK's frame memory goes back to a small pool.
                rgb = np.asanyarray(frames.get_color_frame().get_data()).copy()
                frame_id += 1
                with self._lock:
                    self._frame = (frame_id, time.monotonic(), rgb)
        except Exception as e:
            self.error = str(e)
        finally:
            if original is not None:
                errors = self._apply(sensor, options, original)
                if errors:
                    print(f"[take_photo] could not restore camera settings: {errors}")
            if started:
                try:
                    pipe.stop()
                except Exception:
                    pass


def save_png(rgb: np.ndarray, directory: Path, camera: str) -> Path:
    """Write a PNG, appearing under its final name only once complete."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    path = directory / f"{camera}_{stamp}.png"
    tmp = path.with_suffix(".png.tmp")
    try:
        Image.fromarray(rgb).save(tmp, format="PNG")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


class SliderRow:
    """Label, slider and exact-value box for one integer camera option."""

    def __init__(self, parent, row, label, rng, on_change, log=False):
        self.low, self.high, self.step = rng[:3]
        self.on_change = on_change
        self.log = log and self.low > 0    # the useful exposures are all at the low end
        self.value = int(self.low)

        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        self.scale = ttk.Scale(parent, from_=0.0, to=1.0, command=self._on_slide, takefocus=False)
        self.scale.grid(row=row, column=1, sticky="ew", padx=6)
        self.text = tk.StringVar(value=str(self.value))
        self.spin = ttk.Spinbox(parent, from_=self.low, to=self.high, increment=max(self.step, 1),
                                textvariable=self.text, width=7, command=self._on_text)
        self.spin.grid(row=row, column=2)
        self.spin.bind("<Return>", lambda _: (self._on_text(), parent.winfo_toplevel().focus_set()))
        self.spin.bind("<FocusOut>", lambda _: self._on_text())

    def _to_position(self, value):
        if self.log:
            return math.log(value / self.low) / math.log(self.high / self.low)
        return (value - self.low) / (self.high - self.low)

    def _from_position(self, position):
        if self.log:
            return self.low * (self.high / self.low) ** position
        return self.low + position * (self.high - self.low)

    def _on_slide(self, position):
        value = snap(self._from_position(float(position)), self.low, self.high, self.step)
        if value != self.value:
            self.value = value
            self.text.set(str(value))
            self.on_change()

    def _on_text(self):
        try:
            value = snap(float(self.text.get()), self.low, self.high, self.step)
        except ValueError:
            value = self.value
        changed = value != self.value
        self.show(value)
        if changed:
            self.on_change()

    def show(self, value):
        """Display a value without treating it as a user change."""
        self.value = int(value)
        self.text.set(str(self.value))
        # Moving the widget directly: ttk.Scale.set() would call _on_slide, and
        # rounding through the slider's position could change the value.
        self.scale.configure(value=self._to_position(self.value))

    def set_enabled(self, enabled):
        state = ["!disabled"] if enabled else ["disabled"]
        self.scale.state(state)
        self.spin.state(state)


class ParamsPanel(ttk.LabelFrame):
    """The camera's controls, built from the options that camera actually has."""

    def __init__(self, parent, ranges, on_change, on_toggle):
        super().__init__(parent, text="Camera parameters", padding=8)
        self.columnconfigure(1, weight=1, minsize=150)
        self.on_change = on_change
        self.on_toggle = on_toggle
        self.toggles = {}
        self.sliders = {}
        row = 0
        for key, label in TOGGLES.items():
            if key in ranges:
                var = tk.IntVar()
                ttk.Checkbutton(self, text=label, variable=var, takefocus=False,
                                command=lambda k=key: self._toggled(k)).grid(
                    row=row, column=0, columnspan=3, sticky="w", pady=2)
                self.toggles[key] = var
                row += 1
        for key, label in SLIDERS.items():
            if key in ranges:
                if key == "exposure":
                    # The D455's RGB sensor counts in 100 us units, the D405 in us.
                    label += " (100 µs)" if ranges[key][1] <= 10000 else " (µs)"
                self.sliders[key] = SliderRow(self, row, label, ranges[key],
                                              lambda k=key: self.on_change({k: self.sliders[k].value}),
                                              log=key == "exposure")
                row += 1

    def _toggled(self, key):
        self.update_enabled()
        self.on_toggle({key: self.toggles[key].get()})

    def update_enabled(self):
        for key, slider in self.sliders.items():
            auto = self.toggles.get(DEPENDS_ON.get(key))
            slider.set_enabled(auto is None or not auto.get())

    def values(self) -> dict:
        return {**{k: int(v.get()) for k, v in self.toggles.items()},
                **{k: s.value for k, s in self.sliders.items()}}

    def show(self, values: dict):
        for key, value in values.items():
            if key in self.toggles:
                self.toggles[key].set(int(value))
            elif key in self.sliders:
                self.sliders[key].show(value)
        self.update_enabled()


class App:
    def __init__(self, root: tk.Tk, camera: str, directory: Path):
        self.root = root
        self.camera = None
        self.cameras = {}
        self.shown_id = None
        self.saved_id = None
        self.count = 0
        self.preview = None     # Tk drops an image with no Python reference
        self.panel = None
        self.needs_sync = False
        self.open_note = ""

        root.title("Take photo")
        root.geometry(f"{min(1280, root.winfo_screenwidth())}x"
                      f"{min(800, root.winfo_screenheight())}")
        root.protocol("WM_DELETE_WINDOW", self.close)

        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="Camera").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.camera_var = tk.StringVar(value=camera)
        self.camera_box = ttk.Combobox(top, textvariable=self.camera_var, state="readonly")
        self.camera_box.grid(row=0, column=1, sticky="ew", pady=2)
        self.camera_box.bind("<<ComboboxSelected>>", lambda _: self.open_camera())
        ttk.Button(top, text="Reconnect", takefocus=False,
                   command=self.open_camera).grid(row=0, column=2, sticky="ew", padx=(8, 0))

        ttk.Label(top, text="Save to").grid(row=1, column=0, sticky="w", padx=(0, 8))
        self.dir_var = tk.StringVar(value=str(directory))
        self.dir_entry = ttk.Entry(top, textvariable=self.dir_var)
        self.dir_entry.grid(row=1, column=1, sticky="ew", pady=2)
        self.dir_entry.bind("<Return>", lambda _: root.focus_set())
        ttk.Button(top, text="Browse…", takefocus=False,
                   command=self.browse).grid(row=1, column=2, sticky="ew", padx=(8, 0))

        bottom = ttk.Frame(root, padding=8)
        bottom.pack(side="bottom", fill="x")
        self.take_button = ttk.Button(bottom, text="Take photo (Space)", takefocus=False,
                                      command=self.take, state="disabled")
        self.take_button.pack(side="left", ipady=6, ipadx=12)
        self.status = tk.StringVar()
        self.status_label = ttk.Label(bottom, textvariable=self.status, padding=(12, 0))
        self.status_label.pack(side="left", fill="x", expand=True)

        self.side = ttk.Frame(root, padding=(0, 0, 8, 0))
        self.side.pack(side="right", fill="y")
        buttons = ttk.Frame(self.side)
        buttons.pack(side="bottom", fill="x", pady=(8, 0))
        self.save_button = ttk.Button(buttons, text="Save photo parameters", takefocus=False,
                                      command=self.save_params, state="disabled")
        self.save_button.pack(fill="x")
        self.reset_button = ttk.Button(buttons, text="Reset to camera defaults", takefocus=False,
                                       command=self.reset_params, state="disabled")
        self.reset_button.pack(fill="x", pady=(4, 0))

        self.canvas = tk.Canvas(root, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=(8, 8))
        self.canvas.bind("<Button-1>", lambda _: root.focus_set())

        root.bind("<space>", self.on_space)
        self.open_camera()
        self.poll()

    # -- camera ----------------------------------------------------------
    def open_camera(self):
        self.root.focus_set()
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        self.shown_id = self.saved_id = None
        self.take_button.state(["disabled"])
        self.save_button.state(["disabled"])
        self.reset_button.state(["disabled"])
        if self.panel is not None:
            self.panel.destroy()
            self.panel = None
        try:
            self.cameras = list_cameras()
        except Exception as e:
            self.set_status(f"Could not list cameras: {e}", error=True)
            return
        self.camera_box["values"] = sorted(self.cameras)
        name = self.camera_var.get()
        if name not in self.cameras:
            if not self.cameras:
                self.set_status("No RealSense camera connected", error=True)
                return
            name = sorted(self.cameras)[0]
            self.camera_var.set(name)
        params, self.open_note = {"enable_auto_exposure": 1}, "no saved parameters, auto-exposure on"
        try:
            saved = load_all_params().get(name)
            if saved:
                params, self.open_note = saved, f"loaded parameters from {PARAMS_PATH.name}"
        except Exception as e:
            self.open_note = f"could not read {PARAMS_PATH.name}: {e}"
        self.camera = Camera(self.cameras[name], params)
        self.set_status(f"Opening {name}…")

    def poll(self):
        cam = self.camera
        if cam is not None:
            frame = cam.latest()
            if cam.error:
                self.camera = None
                self.take_button.state(["disabled"])
                self.save_button.state(["disabled"])
                self.reset_button.state(["disabled"])
                self.set_status(f"{cam.error} (is robot_server using the camera? "
                                "Stop it, then press Reconnect)", error=True)
            else:
                self.sync_panel(cam)
                if frame is not None and frame[0] != self.shown_id:
                    if self.shown_id is None:
                        self.take_button.state(["!disabled"])
                        width, height, fps = cam.mode
                        self.set_status(f"{width}x{height} at {fps} fps, {self.open_note}")
                    self.shown_id = frame[0]
                    self.show(frame[2])
        self.root.after(POLL_MS, self.poll)

    def sync_panel(self, cam):
        """Build the panel once the camera is open and mirror what it reads back."""
        error = cam.pop_option_error()
        if error:
            self.set_status(f"Camera refused a setting: {error}", error=True)
            self.needs_sync = True
        if self.panel is None and cam.ranges is not None:
            self.panel = ParamsPanel(self.side, cam.ranges, cam.set_options, self.on_toggle)
            self.panel.pack(side="top", fill="both", expand=True)
            self.needs_sync = True
        if self.panel is not None and self.needs_sync:
            values = cam.settled_values()
            if values is not None:
                self.panel.show(values)
                self.needs_sync = False
                self.save_button.state(["!disabled"])
                self.reset_button.state(["!disabled"])

    def on_toggle(self, values: dict):
        # Leaving an auto mode reads back what it had settled on, which is the
        # natural starting point for adjusting by hand.
        self.camera.set_options(values)
        self.needs_sync = True

    def reset_params(self):
        ranges = self.camera.ranges
        self.camera.set_options({key: ranges[key][3] for key in ranges})
        self.needs_sync = True
        self.set_status("Camera defaults applied, not saved")

    def save_params(self):
        try:
            path = save_camera_params(self.camera_var.get(), active_params(self.panel.values()))
        except Exception as e:
            self.set_status(f"Parameters not saved: {e}", error=True)
            return
        self.set_status(f"Saved {self.camera_var.get()} parameters to {path}")

    def show(self, rgb: np.ndarray):
        """Fit the frame to the canvas. Only the preview is scaled; saves are not."""
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return
        h, w = rgb.shape[:2]
        scale = min(cw / w, ch / h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        self.preview = ImageTk.PhotoImage(Image.fromarray(rgb).resize(size, Image.BILINEAR))
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.preview)

    # -- saving ----------------------------------------------------------
    def browse(self):
        current = Path(self.dir_var.get()).expanduser()
        chosen = filedialog.askdirectory(parent=self.root, title="Save photos to",
                                         initialdir=current if current.is_dir() else Path.home())
        if chosen:
            self.dir_var.set(chosen)
        self.root.focus_set()

    def on_space(self, _event):
        # Space must still type into text boxes and open the camera list.
        if not isinstance(self.root.focus_get(), ttk.Entry):
            self.take()

    def take(self):
        frame = self.camera.latest() if self.camera is not None else None
        if frame is None:
            return
        frame_id, stamp, rgb = frame
        if frame_id == self.saved_id:   # key auto-repeat outrunning the camera
            return
        age = time.monotonic() - stamp
        if age > STALE_AFTER_S:
            self.set_status(f"Not saved: newest frame is {age:.1f} s old", error=True)
            return
        try:
            path = save_png(rgb, Path(self.dir_var.get()).expanduser(), self.camera_var.get())
        except Exception as e:
            self.set_status(f"Not saved: {e}", error=True)
            return
        self.saved_id = frame_id
        self.count += 1
        h, w = rgb.shape[:2]
        self.set_status(f"Saved {path} ({w}x{h}), {self.count} this session")

    def set_status(self, text: str, error: bool = False):
        self.status.set(text)
        self.status_label.configure(foreground="#b00020" if error else "")

    def close(self):
        if self.camera is not None:
            self.camera.stop()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Take full-resolution RealSense photos.")
    parser.add_argument("--camera", default=DEFAULT_CAMERA,
                        help="camera to open first (default: %(default)s)")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR,
                        help="initial save directory (default: %(default)s)")
    args = parser.parse_args()

    root = tk.Tk()
    app = App(root, args.camera, args.dir)
    signal.signal(signal.SIGINT, lambda *_: app.close())
    root.mainloop()


if __name__ == "__main__":
    main()
