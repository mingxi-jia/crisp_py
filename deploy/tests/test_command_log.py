"""python -m deploy.test_command_log -- no robot needed."""
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from deploy.command_log import HEADER, TELEOP_HEADER, CommandLog

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


class FakeClient:
    """An arm that sits 2 mm behind (in x) whatever was last commanded."""
    def __init__(self):
        self.target = np.array([0.4, 0.0, 0.3])

    def get_state(self):
        return SimpleNamespace(timestamp=time.time(), ee_position=self.target - [0.002, 0, 0],
                               ee_quat_xyzw=np.array([1.0, 0, 0, 0]), gripper_value=0.25,
                               joint_values=np.arange(7) / 10)


def main():
    # Read from the source: importing the teleop logger needs ROS.
    import ast
    tree = ast.parse((Path(__file__).parent / "debug_teleop_log.py").read_text())
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("AXES", "HEADER"):
            exec(compile(ast.Module([node], []), "debug_teleop_log", "exec"), ns)
    TELEOP = ns["HEADER"]
    check("leading columns are the teleop log's", TELEOP_HEADER == TELEOP)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "commands.csv"
        fake = FakeClient()
        log = CommandLog("unused", path, hz=200.0, client=fake).start()
        time.sleep(0.05)
        check("no rows before the first command", log.n_rows == 0)
        for k in range(20):
            fake.target = np.array([0.4 + 0.001 * k, 0.0, 0.3])
            log.command(fake.target, [1.0, 0, 0, 0], tick=k // 5, goal_pos=[0.5, 0, 0.3],
                        goal_quat=[1.0, 0, 0, 0], gripper=1.0 if k < 10 else 0.0,
                        limited=("max_step_m",) if k == 19 else (), result={"ok": True, "applied": True})
            time.sleep(0.02)
        summary = log.stop()
        df = pd.read_csv(path)
        check("columns", list(df.columns) == HEADER)
        check("rows logged at the log rate, not the command rate", len(df) > 40 and summary["rows"] == len(df),
              str(len(df)))
        check("error is commanded minus measured", np.allclose(df["pos_err_mm"], 2.0, atol=1e-2)
              and abs(summary["pos_err_mm"]["mean"] - 2.0) < 1e-2, str(summary.get("pos_err_mm")))
        check("command and goal both recorded", np.isclose(df["cmd_x"].iloc[-1], 0.419)
              and np.allclose(df["goal_x"], 0.5))
        check("ticks, gripper command and limits follow the commands",
              df["tick"].iloc[-1] == 3 and df["gripper_cmd"].iloc[0] == 1.0 and df["gripper_cmd"].iloc[-1] == 0.0
              and df["events"].iloc[-1] == "max_step_m" and df["lead_clamped"].iloc[-1] == 1)
        check("measured gripper both ways round", np.allclose(df["gripper_meas"], 0.25)
              and np.allclose(df["gripper_open_meas"], 0.75))

        import matplotlib
        matplotlib.use("Agg")
        from deploy import debug_teleop_plot as plot
        tail = plot.LiveTail(path)
        block = tail.read()
        check("the live plot's reader takes it", block.shape == (len(df), 15))
        pos, rot = plot.axis_errors(block)
        check("live error axes", np.allclose(pos[:, 0], 2.0, atol=1e-2) and np.allclose(rot, 0, atol=1e-6))
        old = sys.argv
        try:
            sys.argv = ["debug_teleop_plot", str(path)]
            plot.main()
        finally:
            sys.argv = old
        check("the static plot renders it", path.with_suffix(".png").exists()
              or any(Path(tmp).glob("*.png")), str(list(Path(tmp).iterdir())))
    print("\nCOMMAND LOG OK" if not FAILED else f"\nFAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
