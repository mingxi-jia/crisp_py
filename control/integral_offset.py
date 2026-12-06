"""A software integral term for the Cartesian impedance controller.

The controller is a spring-damper around the target pose, so a constant load
(payload weight the Franka does not know about) leaves a constant offset of
F / k. It has no integral gain. This adds one from outside: robot_server
shifts the pose it SENDS to the controller by an offset that grows with the
error between the pose the client commanded and the pose measured:

    offset += gain * (commanded - measured) * dt        on the enabled axes
    pose sent = commanded + offset

At rest the offset settles where measured == commanded. Clients are unchanged
and still see, log and record the pose they asked for.

It only integrates when that error is a STEADY offset rather than tracking lag
or contact:

    * the commanded pose has been still (below max_speed) for settle_s;
    * the error is below max_error -- more than that is lag or an obstruction.

The offset is clamped so the extra force it adds, k * offset, never exceeds
max_force newtons on an axis, whatever the stiffness profile.

Deliberately numpy-only so it can be tested without ROS or a robot:

    python -m control.test_integral_offset
"""

import numpy as np

AXES = "xyz"

# Defaults, and the limits a task file may set them within.
DEFAULTS = {
    "axes": "xyz",
    "gain": 5.0,          # 1/s: offset rate per metre of error
    "max_force": 10.5,     # N: cap on k * offset per axis
    "settle_s": 0.04,      # s the command must be still before integrating
    "max_speed": 0.007,   # m/s: the command counts as still below this
    "max_error": 0.02,    # m: larger errors are lag or contact, not sag
} # Per Chunk

# DEFAULTS = {
#     "axes": "xyz",
#     "gain": 2.5,          # 1/s: offset rate per metre of error
#     "max_force": 5.5,     # N: cap on k * offset per axis
#     "settle_s": 0.1,      # s the command must be still before integrating
#     "max_speed": 0.005,   # m/s: the command counts as still below this
#     "max_error": 0.02,    # m: larger errors are lag or contact, not sag
# } # Per Step

LIMITS = {
    "gain": (0.0, 5.0),
    "max_force": (0.0, 15.0),
    "settle_s": (0.0, 10.0),
    "max_speed": (1e-4, 0.1),
    "max_error": (1e-3, 0.1),
}


class IntegralSettingsError(ValueError):
    """An ``integral:`` block that cannot be used."""


def _validate(out: dict) -> dict:
    """Checked copy of a full settings dict; axes may come back empty."""
    unknown = sorted(set(out) - set(DEFAULTS))
    if unknown:
        raise IntegralSettingsError(
            f"integral: unknown setting(s) {unknown}; known: {sorted(DEFAULTS)}")
    out = dict(out)
    axes = str(out["axes"] or "").lower()
    if any(a not in AXES for a in axes):
        raise IntegralSettingsError(f"integral.axes: {out['axes']!r} is not made of x, y, z")
    out["axes"] = "".join(a for a in AXES if a in axes)

    for key, (low, high) in LIMITS.items():
        try:
            value = float(out[key])
        except (TypeError, ValueError) as e:
            raise IntegralSettingsError(f"integral.{key}: not a number ({e})") from e
        if not low <= value <= high:
            raise IntegralSettingsError(
                f"integral.{key}: {value:g} is outside [{low:g}, {high:g}]")
        out[key] = value
    return out


def parse_settings(block: dict | None, enable: bool = False) -> dict | None:
    """Validated settings from a task file's ``integral:`` block.

    Returns None when the integral term is off: no block and no enable.
    enable (the --integral flag) turns it on with the block's values, or the
    defaults when there is no block. Should the block switch every axis off
    (axes: ""), enable turns all three on.
    """
    if block is None and not enable:
        return None
    if block is not None and not isinstance(block, dict):
        raise IntegralSettingsError("integral: expected a mapping of settings")
    unknown = sorted(set(block or {}) - set(DEFAULTS))
    if unknown:
        raise IntegralSettingsError(
            f"integral: unknown setting(s) {unknown}; known: {sorted(DEFAULTS)}")
    out = _validate(dict(DEFAULTS, **(block or {})))
    if enable and not out["axes"]:
        out["axes"] = AXES
    return out if out["axes"] else None


class IntegralOffset:
    """The integrator state: one position offset [m] per base-frame axis."""

    def __init__(self, axes="z", gain=1.0, max_force=5.0, settle_s=0.5,
                 max_speed=0.005, max_error=0.02):
        self.axes = axes
        self.mask = np.array([1.0 if a in axes else 0.0 for a in AXES])
        self.gain = float(gain)
        self.max_force = float(max_force)
        self.settle_s = float(settle_s)
        self.max_speed = float(max_speed)
        self.max_error = float(max_error)
        # Until set_stiffness() is called, assume a stiff controller: that
        # gives the smallest offset, so the force cap holds either way.
        self._k = np.full(3, 1500.0)
        self.max_offset = self.max_force / self._k
        self.offset = np.zeros(3)
        self.integrating = False
        self._last_cmd = None
        self._still_for = 0.0

    def set_stiffness(self, k_xyz):
        """Translational stiffness [N/m] per axis; sets the offset clamp."""
        self._k = np.maximum(np.asarray(k_xyz, dtype=np.float64), 1.0)
        self.max_offset = self.max_force / self._k
        self.offset = np.clip(self.offset, -self.max_offset, self.max_offset)

    def settings(self) -> dict:
        return {key: getattr(self, key) for key in DEFAULTS}

    def configure(self, **changes):
        """Change settings on a running integrator (robot_server's /tune).

        Validated against the same limits as a task file; nothing is applied
        if any value is bad. The offset is kept, except that it is clipped to
        a lowered max_force and zeroed on an axis that is switched off. The
        caller must hold whatever lock guards update().
        """
        new = _validate(dict(self.settings(), **changes))
        self.axes = new["axes"]
        self.mask = np.array([1.0 if a in self.axes else 0.0 for a in AXES])
        for key in LIMITS:
            setattr(self, key, new[key])
        self.max_offset = self.max_force / self._k
        self.offset = np.clip(self.offset * self.mask, -self.max_offset, self.max_offset)

    def reset(self):
        """Forget the offset, e.g. after homing."""
        self.offset = np.zeros(3)
        self.hold()

    def hold(self):
        """Keep the offset but restart the settle timer.

        Called whenever integration is suspended from outside (paused, a
        goto in progress, nothing commanded), so it does not resume on a
        stale notion of how long the command has been still.
        """
        self._last_cmd = None
        self._still_for = 0.0
        self.integrating = False

    def update(self, commanded, measured, dt: float) -> np.ndarray:
        """Advance by dt seconds; returns the offset to add to the command."""
        commanded = np.asarray(commanded, dtype=np.float64)
        measured = np.asarray(measured, dtype=np.float64)
        self.integrating = False
        last, self._last_cmd = self._last_cmd, commanded.copy()
        if last is None or dt <= 0.0:
            self._still_for = 0.0
            return self.offset
        if np.linalg.norm(commanded - last) / dt > self.max_speed:
            self._still_for = 0.0
            return self.offset
        self._still_for += dt
        if self._still_for < self.settle_s:
            return self.offset
        error = commanded - measured
        if np.linalg.norm(error) > self.max_error:
            return self.offset
        self.integrating = True
        self.offset = np.clip(self.offset + self.gain * error * dt * self.mask,
                              -self.max_offset, self.max_offset)
        return self.offset

    def status(self) -> dict:
        return {
            "axes": self.axes,
            "gain": self.gain,
            "max_force": self.max_force,
            "settle_s": self.settle_s,
            "max_speed": self.max_speed,
            "max_error": self.max_error,
            "max_offset_mm": [round(1e3 * v, 2) for v in self.max_offset * self.mask],
            "offset_mm": [round(1e3 * v, 2) for v in self.offset],
            "integrating": bool(self.integrating),
            "at_limit": bool(np.any((np.abs(self.offset) >= self.max_offset - 1e-9)
                                    & (self.mask > 0))),
        }
