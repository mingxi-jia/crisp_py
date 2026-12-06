"""Synthetic checks for record/robot_recorder.py and the server's /frames
packing. No robot, no cameras, no input devices.

Run with ``python -m record.test_robot_recorder``.
"""

import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from record.robot_recorder import (Bundler, MotionGate, RobotEpisode, ServerCamera, parse_args,
                                   robot_columns, state_columns)
from record.tests.test_recorder import check

W, H = 64, 48


def frames(i, cams, ir_cams, skip=()):
    """What RobotClient.get_frames returns: camera c shows grey level 10*i + index."""
    out = {}
    for k, c in enumerate(cams):
        if c in skip:
            continue
        out[c] = {"rgb": np.full((H, W, 3), 10 * i + k, np.uint8),
                  "ir_left": np.full((H, W), 10 * i + k + 1, np.uint8) if c in ir_cams else None,
                  "ir_right": np.full((H, W), 10 * i + k + 2, np.uint8) if c in ir_cams else None,
                  "stamp": 1000.0 + i / 15, "ts_ms": 5000.0 + 1000 * i / 15, "frame_no": 100 + i}
    return out


def fake_state(i):
    pose = SimpleNamespace(position=np.array([.4, 0, .3]) + i / 100,
                           orientation=SimpleNamespace(as_quat=lambda: np.array([0, 0, 0, 1.0])))
    return SimpleNamespace(joint_values=np.arange(7) + i / 10, ee_position=np.array([.4, 0, .2]) + i / 100,
                           ee_quat_xyzw=np.array([0, 0, 0, 1.0]), ft_wrench=np.zeros(6),
                           gripper_value=0.25, gripper_width_mm=21.0, fingertip_pose=pose)


def fake_action(i):
    return SimpleNamespace(position=np.array([.4, 0, .3]) + i / 100, quat_xyzw=np.array([0, 0, 0, 1.0]),
                           delta=np.full(6, i / 1000), motion=np.full(6, i / 10), button=bool(i % 2),
                           gripper_latched=1.0 if i < 6 else 0.0)


def count_frames(path):
    import av
    with av.open(str(path)) as c:
        return sum(1 for _ in c.decode(video=0))


def main():
    print("=== motion gate ===")
    q0 = np.zeros(7)
    g = MotionGate(joint_threshold=0.002, gripper_threshold=0.01)
    check("first sample is always written", g.accept(q0, 1.0, 1.0))
    check("identical sample is skipped", not g.accept(q0, 1.0, 1.0))
    check("sub-threshold jitter is skipped", not g.accept(q0 + 0.0019, 1.0, 1.0))
    check("one joint over the threshold is written", g.accept(q0 + np.eye(7)[3] * 0.002, 1.0, 1.0))
    # Slow drift: 0.0006 rad a tick is under the threshold every tick, but it is
    # measured from the last WRITTEN sample, so every 4th tick gets written.
    g.reset()
    kept = [g.accept(q0 + 0.0006 * i) for i in range(41)]
    check("slow motion accumulates past the threshold", sum(kept) == 11, f"{sum(kept)} of 41 written")
    g.reset()
    g.accept(q0, 1.0, 1.0)
    check("gripper motion with a still arm is written", g.accept(q0, 0.98, 1.0))
    check("small gripper noise is skipped", not g.accept(q0, 0.975, 1.0))
    check("a flipped gripper command is written", g.accept(q0, 0.975, 0.0))
    check("missing gripper reading does not crash or trigger", not g.accept(q0, None, 0.0))
    s = g.stats()
    check("stats count samples", (s["samples"], s["written"], s["skipped"]) == (5, 3, 2), str(s))
    g0 = MotionGate(0.0, 0.01)
    check("threshold 0 writes everything", all(g0.accept(q0) for _ in range(5)))

    print("=== arguments ===")
    a = parse_args(["--out", "x"])
    check("--out names the output folder", a.out == "x" and a.title == "episode")
    check("defaults", a.joint_threshold > 0 and a.ir_cameras is None)

    print("=== server /frames packing ===")
    from control.robot_server import RobotServer

    class FakeCams:
        camera_names = ["cam1", "inhand"]
        n = {"cam1": 7, "inhand": 3}
        def frameset(self, name, ir=True):
            f = frames(1, self.camera_names, ["cam1", "inhand"] if ir else [])[name]
            return f | {"frame_no": self.n[name]}
        def frame_no(self, name):
            self.n[name] += 1                       # a new frame arrives on every poll
            return self.n[name]
    srv = SimpleNamespace(cameras=FakeCams())
    data, served = RobotServer.frames_npz(srv, None, ["cam1"], "cam1", 8, 0.5)
    z = np.load(io.BytesIO(data))
    check("all cameras served", served == ["cam1", "inhand"] and list(z["cameras"]) == served)
    check("IR only for the cameras asked", "cam1/ir_left" in z.files and "inhand/ir_left" not in z.files)
    check("frame number and timestamps packed", int(z["cam1/frame_no"]) >= 8 and float(z["cam1/ts_ms"]) > 0)
    check("rgb intact", z["inhand/rgb"].shape == (H, W, 3))

    print("=== bundling ===")
    names, ir_names = ["cam1", "cam2", "agentview", "inhand"], ["cam1", "cam2", "agentview"]
    info = {"serial": "1", "width": W, "height": H, "fps": 15, "ir": True, "emitter": False,
            "model": "Intel RealSense D455", "sensors": {"rgb_gain": 95},
            "device_calibration": {"serial": "1", "color": {"fx": 1.0}}}
    cams = [ServerCamera(n, info, n in ir_names) for n in names]
    check("in-hand is recorded colour only", [c.cfg.ir for c in cams] == [True, True, True, False])
    b = Bundler(cams)
    s0, st0 = b.bundle(frames(0, names, ir_names))
    check("fresh frames are not stale", st0 == [False] * 4 and s0[0].ir_left is not None and s0[3].ir_left is None)
    s1, st1 = b.bundle(frames(1, names, ir_names, skip=("cam2",)))
    check("a camera missing from the response repeats its last frame as stale",
          st1 == [False, True, False, False] and s1[1] is s0[1])
    f2 = frames(2, names, ir_names); f2["agentview"]["frame_no"] = s1[2].frame_no
    _, st2 = b.bundle(f2)
    check("an unchanged frame number is stale", st2 == [False, False, True, False])
    b.reset()
    s3, st3 = b.bundle(frames(3, names, ir_names, skip=("inhand",)))
    check("a camera with no frame yet gives a black stale frame", st3[3] and not s3[3].color.any())

    print("=== gated episode in the pedal layout ===")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "episode_001"
        d.mkdir()
        cfg_file = Path(tmp) / "cameras_test.yaml"
        cfg_file.write_text("cameras: {}\n")
        ep = RobotEpisode(d, cams, 15.0, SimpleNamespace(crf=18, queue=45, config=str(cfg_file),
                                                         camera_info=None,
                                                         extra_meta={"robot_config.json": '{"compliance": "normal"}\n'}),
                          {"kind": "robot_recording", "task": "t", "inhand_camera": "inhand",
                           "gripper_one_is": "open"})
        gate, b = MotionGate(0.002, 0.01), Bundler(cams)
        # Each pose is held for three samples: two of every three are a robot standing still.
        for i in range(30):
            st, act = fake_state(i // 3), fake_action(i // 3)
            if gate.accept(st.joint_values, st.gripper_value, act.gripper_latched):
                samples, stale = b.bundle(frames(i, names, ir_names))
                ep.add(samples, stale, state_columns(st), robot_columns(st, act, None, 2000.0 + i))
        ep.info["motion_gate"] = gate.stats()
        ep.finish("saved")
        z = np.load(d / "frames.npz")
        meta = json.loads((d / "rollout.json").read_text())
        check("10 of 30 samples written", ep.n_frames == 10 and meta["n_frames"] == 10)
        check("gate counts in rollout.json",
              (meta["motion_gate"]["samples"], meta["motion_gate"]["skipped"]) == (30, 20))
        check("status saved", meta["status"] == "saved", meta["status"])
        files = sorted(p.name for p in d.iterdir())
        want = sorted([f"{c}.mp4" for c in names] + [f"{c}_ir_{s}.mkv" for c in ir_names for s in ("left", "right")]
                      + ["frames.npz", "rollout.json"])
        check("files are the pedal layout, IR for the three D455s only", files == want, str(files))
        from record.pedal_record import shared_meta
        m = Path(tmp) / "meta"
        check("configs are in the task folder, once", meta["meta_dir"] == "../meta"
              and sorted(q.name for q in m.iterdir()) == ["camera_config.yaml", "device_calibration.json",
                                                          "robot_config.json"],
              str(sorted(q.name for q in m.iterdir())) if m.exists() else "no meta/")
        same = {q.name: q.read_bytes() for q in m.iterdir()}
        check("same configuration reuses meta/", shared_meta(Path(tmp), same) == m)
        changed = {**same, "robot_config.json": b'{"compliance": "stiff1000"}\n'}
        m2 = shared_meta(Path(tmp), changed)
        check("a changed configuration gets meta_002, meta/ untouched",
              m2.name == "meta_002" and (m / "robot_config.json").read_bytes() == same["robot_config.json"]
              and shared_meta(Path(tmp), changed) == m2, m2.name)
        check("every video has one frame per row",
              all(count_frames(d / f) == 10 for f in files if f.endswith((".mp4", ".mkv"))))
        check("pedal columns present", all(k in z.files for k in (
            "t", "cam_ts_ms", "cam_frame", "stale", "state_t", "gripper", "gripper_width_mm",
            "tcp_pos", "tcp_quat_xyzw", "joint_values", "ft_wrench")))
        check("rows are the moving samples, in order",
              np.allclose(z["joint_values"][:, 0], np.arange(10) / 10))
        check("frame numbers recorded per camera", z["cam_frame"].shape == (10, 4)
              and list(z["cam_frame"][:, 0]) == [100 + 3 * i for i in range(10)])
        check("robot columns present", z["fingertip_pos"].shape == (10, 3)
              and z["action_fingertip_quat_xyzw"].shape == (10, 4) and z["action_delta"].shape == (10, 6)
              and z["spacemouse_motion"].shape == (10, 6))
        check("held gripper command recorded", list(z["action_gripper"]) == [1.0] * 6 + [0.0] * 4)
        check("no joint action in cartesian space", np.isnan(z["action_joint_position"]).all())
        check("gripper state recorded", np.allclose(z["gripper"], 0.75) and np.allclose(z["gripper_width_mm"], 0.75 * 85)
              and meta["gripper_one_is"] == "open")
        import cv2
        cap = cv2.VideoCapture(str(d / "cam2_ir_left.mkv")); cap.set(1, 4); ok, f = cap.read()
        check("IR is lossless and row-aligned", ok and int(f[0, 0, 0]) == 10 * 12 + 1 + 1, str(f[0, 0]))

        from record.inspect_data import Episode as Viewed, find_episodes
        ready, _ = find_episodes(Path(tmp))
        v = Viewed(ready[0])
        check("record/inspect_data.py opens it", v.n == 10 and v.cams == names
              and "ir_left" in v.files["cam1"] and "ir_left" not in v.files["inhand"])
    print("\nROBOT RECORDER OK")


if __name__ == "__main__":
    main()
