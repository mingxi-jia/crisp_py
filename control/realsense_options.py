"""Image options of a RealSense beyond exposure and gain, shared by everything
that opens a camera: the robot server (control/realsense_direct.py), the pedal
recorder and the tuning GUI (record/pedal_record.py, record/tune_cameras.py).

Keys, as they appear per camera in config/cameras.yaml (all optional; an
absent key leaves the device as it is):

    auto_white_balance      bool   colour sensor picks the colour temperature
    white_balance           K      2800-6500; giving it implies auto off
    brightness, contrast, saturation, sharpness, gamma, hue
    backlight_compensation  bool
    laser_power             D455 dot projector power (matters only with emitter on)

On a D455 the colour options live on the RGB sensor and laser_power on the
stereo module; on a D405 colour comes off the stereo module, which has no
laser. Each option goes to whichever sensor supports it.
"""

from __future__ import annotations

import numpy as np

# yaml key -> pyrealsense2 rs.option name
IMAGE_OPTIONS = {
    "auto_white_balance": "enable_auto_white_balance",
    "white_balance": "white_balance",
    "brightness": "brightness",
    "contrast": "contrast",
    "saturation": "saturation",
    "sharpness": "sharpness",
    "gamma": "gamma",
    "hue": "hue",
    "backlight_compensation": "backlight_compensation",
    "laser_power": "laser_power",
}
IMAGE_KEYS = tuple(IMAGE_OPTIONS)


def image_option_ranges(dev) -> dict[str, dict]:
    """{key: {min, max, step, default, value}} for the image options this
    device has, read from the first sensor supporting each."""
    import pyrealsense2 as rs

    out = {}
    for key, name in IMAGE_OPTIONS.items():
        opt = getattr(rs.option, name)
        for sensor in dev.query_sensors():
            if not sensor.supports(opt):
                continue
            try:
                r = sensor.get_option_range(opt)
                out[key] = {"min": r.min, "max": r.max, "step": r.step or 1.0,
                            "default": r.default, "value": sensor.get_option(opt)}
            except Exception:
                pass
            break
    return out


def apply_image_options(dev, values: dict, label: str = "camera") -> None:
    """Set the given image options (None / absent = leave alone) on every
    sensor that supports them, clamped and snapped to the sensor's range.
    white_balance without auto_white_balance turns auto off; with auto on the
    temperature is the sensor's to choose, so it is not sent."""
    import pyrealsense2 as rs

    values = {k: values.get(k) for k in IMAGE_KEYS if values.get(k) is not None}
    if not values:
        return
    if "white_balance" in values and "auto_white_balance" not in values:
        values["auto_white_balance"] = False
    if values.get("auto_white_balance"):
        values.pop("white_balance", None)
    for sensor in dev.query_sensors():
        for key in IMAGE_KEYS:                 # auto_white_balance first, by construction
            if key not in values:
                continue
            opt = getattr(rs.option, IMAGE_OPTIONS[key])
            if not sensor.supports(opt):
                continue
            try:
                r = sensor.get_option_range(opt)
                v = float(values[key])
                if r.step:
                    v = r.min + round((v - r.min) / r.step) * r.step
                sensor.set_option(opt, max(r.min, min(r.max, v)))
            except Exception as e:
                print(f"[{label}] could not set {key} on {sensor.get_info(rs.camera_info.name)}: {e}")


def device_calibration(profile, c) -> dict:
    """The device's own (factory) calibration for the streams as configured:
    intrinsics + distortion of colour and both IR imagers at the recorded size,
    and the extrinsics between them (p_to = R p_from + t, R row-major, metres).
    c: anything with .serial and .ir (a recorder CamCfg or a server CameraSpec)."""
    import pyrealsense2 as rs

    def intr(sp):
        i = sp.as_video_stream_profile().get_intrinsics()
        return {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "ppx": i.ppx,
                "ppy": i.ppy, "model": str(i.model).split(".")[-1], "coeffs": list(i.coeffs)}

    def extr(a, b):
        e = a.get_extrinsics_to(b)
        return {"R": np.asarray(e.rotation).reshape(3, 3).T.tolist(), "t": list(e.translation)}

    color = profile.get_stream(rs.stream.color)
    out = {"serial": c.serial, "color": intr(color)}
    if c.ir:
        ir1, ir2 = profile.get_stream(rs.stream.infrared, 1), profile.get_stream(rs.stream.infrared, 2)
        out |= {"ir_left": intr(ir1), "ir_right": intr(ir2),
                "ir_left_to_color": extr(ir1, color), "ir_left_to_ir_right": extr(ir1, ir2),
                "stereo_baseline_m": abs(ir1.get_extrinsics_to(ir2).translation[0])}
    return out


def frame_meta(color_frame, ir_frame, rgb_100us: bool) -> dict:
    """{rgb,ir}_{exposure_us,gain,auto} from frame metadata, where the device reports
    them (a D455's RGB sensor gives no exposure while auto-exposure runs)."""
    import pyrealsense2 as rs

    md, out = rs.frame_metadata_value, {}
    for tag, f in (("rgb", color_frame), ("ir", ir_frame)):
        if not f:
            continue
        for key, m in (("exposure_us", md.actual_exposure), ("gain", md.gain_level), ("auto", md.auto_exposure)):
            if f.supports_frame_metadata(m):
                v = f.get_frame_metadata(m)
                out[f"{tag}_{key}"] = v * 100 if (key == "exposure_us" and tag == "rgb" and rgb_100us) else v
    return out
