"""deploy/rollout_prompt.py and the ready / rollout / label / home loop of deploy_sphere. No robot needed."""

import json
import os
import pty

import pytest

from deploy import rollout_prompt as rp


def test_save_review_merges(tmp_path):
    path = tmp_path / "rollout.json"
    path.write_text(json.dumps({"status": "reset by user", "ticks": 12}))
    assert rp.save_review(path, "success", "clean") == {"outcome": "success", "notes": "clean"}
    assert json.loads(path.read_text()) == {"status": "reset by user", "ticks": 12,
                                            "review": {"outcome": "success", "notes": "clean"}}
    rp.save_review(path, None)
    assert json.loads(path.read_text())["review"] == {"outcome": None, "notes": ""}
    rp.save_review(tmp_path / "rollout_002.json", "fail")          # no video: the file is created
    assert json.loads((tmp_path / "rollout_002.json").read_text()) == {"review": {"outcome": "fail", "notes": ""}}
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_key_reader_disabled_without_a_terminal(tmp_path):
    with open(tmp_path / "f", "w+") as f, rp.KeyReader(f) as keys:
        assert not keys.enabled
        assert keys.poll() == "" and keys.wait("r") is None
        keys.flush()


def test_key_reader_on_a_terminal():
    master, slave = pty.openpty()
    with os.fdopen(slave, "r") as stream, rp.KeyReader(stream) as keys:
        assert keys.enabled and keys.poll() == ""
        os.write(master, b"xR")
        assert keys.wait("rq") == "r"          # no Enter needed; others skipped; case folded
        os.write(master, b"rr")
        keys.flush()
        assert keys.poll() == ""               # typed-ahead keys are forgotten
        os.write(master, b"q")
        assert keys.wait("rq") == "q"
    os.close(master)


class FakeKeys:
    def __init__(self, script):
        self.script, self.flushes = list(script), 0

    def flush(self):
        self.flushes += 1

    def wait(self, accept=None):
        return self.script.pop(0)


def test_session_order(tmp_path):
    from deploy.deploy_sphere import session

    log = []
    robot = type("R", (), {"home": lambda self: log.append("home")})()

    def rollout(episode):
        log.append(f"rollout {episode}")
        d = tmp_path / f"t_{episode:03d}"
        d.mkdir()
        return ("reset by user" if episode == 1 else "max_steps"), str(d / "rollout.json")

    def ask(name, ended, keys):
        log.append(f"ask {name} {ended}")
        return ("success", "") if name == "t_001" else ("fail", "slipped")

    keys = FakeKeys("rrq")
    assert session(robot, keys, rollout, ask=ask) == 2
    assert log == ["rollout 1", "ask t_001 reset by user", "home",
                   "rollout 2", "ask t_002 max_steps", "home"]
    assert keys.flushes == 3                   # before every READY
    assert json.loads((tmp_path / "t_001" / "rollout.json").read_text())["review"]["outcome"] == "success"
    assert json.loads((tmp_path / "t_002" / "rollout.json").read_text())["review"] == {
        "outcome": "fail", "notes": "slipped"}


def test_session_ctrl_c_does_not_home(tmp_path):
    from deploy.deploy_sphere import session

    log = []
    robot = type("R", (), {"home": lambda self: log.append("home")})()
    n = session(robot, FakeKeys("rr"), lambda ep: ("stopped by user", str(tmp_path / "rollout.json")),
                ask=lambda *a: log.append("ask"))
    assert n == 1 and log == []


def _dialog():
    try:
        d = rp.LabelDialog("t_001", "reset by user")
    except Exception as e:
        pytest.skip(f"no display: {e}")
    d.root.update()
    d.root.focus_force()
    d.root.update()
    return d


def _press(d, widget, keysym):
    widget.event_generate(f"<Key-{keysym}>")
    if d.result is None:
        d.root.update()


def test_dialog_hotkeys():
    d = _dialog()
    _press(d, d.root, "s")
    assert d.outcome == "success" and d.banner.cget("text") == "SUCCESS"
    _press(d, d.root, "f")
    assert d.outcome == "fail" and d.banner.cget("text") == "FAILURE"
    _press(d, d.root, "Return")
    assert d.result == ("fail", "")


def test_dialog_note():
    d = _dialog()
    _press(d, d.root, "t")
    assert d.root.focus_get() is d.entry and d.entry.get() == ""     # the t itself is not typed
    for k in "fast":                                                  # f and s are text here, not labels
        _press(d, d.entry, k)
    assert d.entry.get() == "fast" and d.outcome is None
    _press(d, d.entry, "Escape")
    assert d.root.focus_get() is d.root
    _press(d, d.root, "s")
    _press(d, d.root, "Return")
    assert d.result == ("success", "fast")
