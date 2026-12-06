#!/usr/bin/env python3
"""Live terminal view of the Franka Pilot buttons.

Listens to /franka/pilot_buttons (sensor_msgs/Joy) and draws the pad,
highlighting held buttons and logging each press (0 -> 1 transition).

    python scripts/pilot_buttons_viz.py
"""

import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, String

# Index in Joy.buttons -> label
BUTTONS = ["UP", "LEFT", "RIGHT", "DOWN", "CHECK", "CROSS", "CIRCLE"]
UP, LEFT, RIGHT, DOWN, CHECK, CROSS, CIRCLE = range(7)

ON = "\033[1;30;42m"  # black on green
OFF = "\033[2m"  # dim
RESET = "\033[0m"


def cell(state, i, text):
    pressed = i < len(state) and state[i]
    return f"{ON if pressed else OFF}{text}{RESET}"


class PilotViz(Node):
    def __init__(self):
        super().__init__("pilot_buttons_viz")
        qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.state = [0] * len(BUTTONS)
        self.available = None
        self.mode = "?"
        self.log = []
        self.create_subscription(Joy, "/franka/pilot_buttons", self.on_buttons, qos)
        self.create_subscription(Bool, "/franka/pilot_buttons/available", self.on_avail, qos)
        self.create_subscription(String, "/franka/pilot_mode", self.on_mode, qos)
        self.draw()

    def on_buttons(self, msg):
        new = list(msg.buttons)
        for i, (old, cur) in enumerate(zip(self.state, new)):
            if not old and cur:
                name = BUTTONS[i] if i < len(BUTTONS) else f"#{i}"
                self.log.append(f"{time.strftime('%H:%M:%S')}  {name} pressed")
        self.log = self.log[-10:]
        self.state = new
        self.draw()

    def on_avail(self, msg):
        self.available = msg.data
        self.draw()

    def on_mode(self, msg):
        self.mode = msg.data
        self.draw()

    def draw(self):
        s = self.state
        avail = {None: "?", True: "yes", False: "NO"}[self.available]
        lines = [
            f"Franka Pilot   available: {avail}   mode: {self.mode}",
            "",
            f"           {cell(s, UP, '[ ^ ]')}",
            f"     {cell(s, LEFT, '[ < ]')}       {cell(s, RIGHT, '[ > ]')}",
            f"           {cell(s, DOWN, '[ v ]')}",
            "",
            f"   {cell(s, CHECK, '[ check ]')}  {cell(s, CROSS, '[ cross ]')}  {cell(s, CIRCLE, '[ circle ]')}",
            "",
            f"raw: {s}",
            "",
            "Recent presses:",
            *(self.log or ["  (none yet)"]),
            "",
            "Ctrl+C to quit",
        ]
        print("\033[H\033[2J" + "\n".join(lines), flush=True)


def main():
    rclpy.init()
    node = PilotViz()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
