"""Checks for control/integral_offset.py against a simulated arm.

    python -m control.test_integral_offset

The arm model is the one measured on this cell: a first-order response to the
target (time constant 0.2 s) behind 50 ms of dead time, with a constant load
that leaves a steady offset of F / k.
"""

import collections

import numpy as np

from control.integral_offset import (IntegralOffset, IntegralSettingsError,
                                     parse_settings)

DT = 0.02
K = 500.0


class Arm:
    """First-order lag + dead time around the sent target, sagging by F / k."""

    def __init__(self, start, sag_n=(0.0, 0.0, -3.0), tau=0.2, delay_s=0.05,
                 blocked_above_z=None):
        self.pos = np.asarray(start, dtype=np.float64).copy()
        self.sag = np.asarray(sag_n) / K
        self.tau = tau
        self.queue = collections.deque([self.pos.copy()] * max(1, round(delay_s / DT)))
        self.blocked_above_z = blocked_above_z

    def step(self, target):
        self.queue.append(np.asarray(target, dtype=np.float64).copy())
        goal = self.queue.popleft() + self.sag
        self.pos = self.pos + (goal - self.pos) * DT / self.tau
        if self.blocked_above_z is not None:
            self.pos[2] = min(self.pos[2], self.blocked_above_z)
        return self.pos


def run(integ, arm, commands):
    """Play commanded positions through the loop; returns (measured, offsets)."""
    measured, offsets = [], []
    for cmd in commands:
        offset = integ.update(cmd, arm.pos, DT)
        arm.step(cmd + offset)
        measured.append(arm.pos.copy())
        offsets.append(offset.copy())
    return np.array(measured), np.array(offsets)


def make(**kw):
    integ = IntegralOffset(**kw)
    integ.set_stiffness([K, K, K])
    return integ


def test_removes_steady_sag():
    cmd = np.array([0.5, 0.0, 0.3])
    arm = Arm(cmd + [0, 0, -0.006])
    measured, offsets = run(make(), arm, [cmd] * 600)          # 12 s
    assert abs(measured[-1, 2] - cmd[2]) < 2e-4, measured[-1]
    assert abs(offsets[-1, 2] - 0.006) < 2e-4, offsets[-1]
    assert np.all(offsets[:, :2] == 0.0), "x and y are off by default"
    # No overshoot worth the name: the arm never rises above the command.
    assert measured[:, 2].max() < cmd[2] + 5e-4, measured[:, 2].max()


def test_clamp_caps_the_force():
    cmd = np.array([0.5, 0.0, 0.3])
    arm = Arm(cmd, sag_n=(0, 0, -8.0))                         # needs 16 mm
    integ = make(max_force=5.0, max_error=0.05)
    _, offsets = run(integ, arm, [cmd] * 1500)
    assert abs(offsets[-1, 2] - 5.0 / K) < 1e-9, offsets[-1]
    assert K * np.abs(offsets).max() <= 5.0 + 1e-9
    assert integ.status()["at_limit"]


def test_clamp_follows_stiffness():
    integ = IntegralOffset(max_force=5.0)
    integ.set_stiffness([1500.0] * 3)
    assert np.allclose(integ.max_offset, 5.0 / 1500.0)
    integ.offset = np.array([0.0, 0.0, 0.003])
    integ.set_stiffness([3000.0] * 3)                          # stiffer: shrink
    assert np.allclose(integ.offset[2], 5.0 / 3000.0)


def test_frozen_while_the_command_moves():
    start = np.array([0.5, 0.0, 0.2])
    ramp = [start + [0, 0, 0.05 * i * DT] for i in range(200)]  # 50 mm/s up, 4 s
    arm = Arm(start, sag_n=(0, 0, 0))                           # lag only, no sag
    integ = make()
    _, offsets = run(integ, arm, ramp)
    assert np.all(offsets == 0.0), "tracking lag must not be integrated"


def test_waits_for_the_arm_to_settle():
    start = np.array([0.5, 0.0, 0.2])
    ramp = [start + [0, 0, 0.1 * i * DT] for i in range(50)]    # 100 mm/s, 1 s
    hold = [ramp[-1]] * 400
    arm = Arm(start, sag_n=(0, 0, 0))
    measured, offsets = run(make(), arm, ramp + hold)
    # The 20 mm of lag at the stop decays before integration starts, so almost
    # nothing is picked up and the arm does not overshoot the stop.
    assert np.abs(offsets).max() < 5e-4, np.abs(offsets).max()
    assert measured[:, 2].max() < ramp[-1][2] + 5e-4


def test_ignores_large_errors():
    cmd = np.array([0.5, 0.0, 0.3])
    arm = Arm(cmd + [0, 0, -0.04], blocked_above_z=cmd[2] - 0.04)  # held 40 mm low
    _, offsets = run(make(), arm, [cmd] * 500)
    assert np.all(offsets == 0.0), "a 40 mm error is an obstruction, not sag"


def test_blocked_within_tolerance_stops_at_the_clamp():
    cmd = np.array([0.5, 0.0, 0.3])
    arm = Arm(cmd + [0, 0, -0.01], sag_n=(0, 0, 0), blocked_above_z=cmd[2] - 0.01)
    integ = make(max_force=5.0)
    _, offsets = run(integ, arm, [cmd] * 1500)
    assert abs(K * offsets[-1, 2] - 5.0) < 1e-6, "pushes up to the cap, no further"


def test_reset_and_hold():
    cmd = np.array([0.5, 0.0, 0.3])
    integ = make()
    run(integ, Arm(cmd + [0, 0, -0.006]), [cmd] * 300)
    assert integ.offset[2] > 0.003
    kept = integ.offset.copy()
    integ.hold()
    assert np.array_equal(integ.offset, kept)
    # After a hold the settle timer restarts: no integration for settle_s.
    for _ in range(int(0.4 / DT)):
        integ.update(cmd, cmd - [0, 0, 0.005], DT)
    assert np.array_equal(integ.offset, kept)
    integ.reset()
    assert np.all(integ.offset == 0.0)


def test_settings():
    assert parse_settings(None) is None
    assert parse_settings(None, enable=True)["axes"] == "xyz"
    assert parse_settings({"axes": "x"}, enable=True)["axes"] == "x"
    assert parse_settings({"axes": ""}, enable=True)["axes"] == "xyz"
    assert parse_settings({"axes": ""}) is None
    assert parse_settings({"axes": "yx"})["axes"] == "xy"
    assert parse_settings({"gain": 0.5})["gain"] == 0.5
    for bad in ({"gain": 50}, {"max_force": 100}, {"axes": "q"},
                {"typo": 1}, {"gain": "fast"}, [1, 2]):
        try:
            parse_settings(bad)
        except IntegralSettingsError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_configure_live():
    cmd = np.array([0.5, 0.0, 0.3])
    integ = make(axes="xyz", max_force=5.0)
    integ.offset = np.array([0.004, -0.004, 0.008])
    integ.configure(gain=3.0, settle_s=0.1)
    assert integ.gain == 3.0 and integ.settle_s == 0.1
    assert np.allclose(integ.offset, [0.004, -0.004, 0.008]), "offset is kept"
    integ.configure(max_force=2.0)                             # 4 mm at K
    assert np.allclose(integ.offset, [0.004, -0.004, 0.004]), integ.offset
    integ.configure(axes="z")
    assert np.allclose(integ.offset, [0.0, 0.0, 0.004]), "x, y dropped"
    for bad in ({"gain": 50}, {"typo": 1}, {"axes": "q"}, {"gain": 1.0, "max_force": 99}):
        try:
            integ.configure(**bad)
        except IntegralSettingsError:
            continue
        raise AssertionError(f"accepted {bad!r}")
    assert integ.gain == 3.0, "a rejected change applies nothing"
    integ.configure(axes="")                                   # off, live
    assert np.all(integ.offset == 0.0)
    for _ in range(100):
        integ.update(cmd, cmd - [0, 0, 0.005], DT)
    assert np.all(integ.offset == 0.0)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"INTEGRAL OFFSET OK ({len(tests)} checks)")
