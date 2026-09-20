# SPDX-License-Identifier: BSD-3-Clause

"""Isolation test for the /cmd_vel teleop bridge: launches Isaac Sim, enables the ROS2
bridge, and spins TwistSubscriber in a loop, printing every received Twist message and the
command tensor that would be handed to the policy. No robot, physics, IsaacLab import, or
policy -- isolates whether teleop.py's rclpy subscription works at all, independent of
everything else in launch_twip_isaacsim.py.
"""

import sys
from pathlib import Path

_ISAACSIM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ISAACSIM_ROOT / "include"))

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import isaacsim.core.experimental.utils.app as app_utils

from teleop import TwistSubscriber

app_utils.enable_extension("isaacsim.ros2.bridge")
simulation_app.update()

teleop = TwistSubscriber(topic="/cmd_vel")
print("[INFO] Listening on /cmd_vel")

frame_count = 0
try:
    while simulation_app.is_running():
        simulation_app.update()
        teleop.spin()

        command = [0.0, teleop.linear_x, teleop.angular_z]
        if frame_count % 30 == 0:
            print(f"[CMD] teleop.linear_x={teleop.linear_x:.3f} teleop.angular_z={teleop.angular_z:.3f} command={command}")

        frame_count += 1
except KeyboardInterrupt:
    pass
finally:
    teleop.close()

simulation_app.close()
