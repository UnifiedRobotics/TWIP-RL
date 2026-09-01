# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class TeleopVelocityCommand:
    """Overrides the ``base_velocity`` command term each step from a ROS 2 Twist topic.

    Subscribes to *topic* (``geometry_msgs/msg/Twist``, as published by ``teleop_twist_joy``
    in the ``twip`` ROS 2 package's ``joystick.launch.py``) and maps ``linear.x`` ->
    commanded forward speed and ``angular.z`` -> commanded yaw rate. Note: this task's
    trained command convention puts forward speed in the *y* slot of the (x, y, yaw)
    command vector -- the curriculum only ever ramps ``ranges.lin_vel_y``, the only
    nonzero-weighted linear reward is ``track_lin_vel_y_exp``, and ``VelocityPlot`` reads
    ``cmd[1]`` as "forward" -- so this class writes into index 1, not index 0.

    Must be constructed after the ``isaacsim.ros2.bridge`` extension has been enabled
    (which itself requires a live ``SimulationApp``), since ``rclpy`` here is the
    Omniverse-compiled build provided by that extension, not the system ``rclpy``.
    """

    def __init__(self, topic: str = "/cmd_vel", command_name: str = "base_velocity"):
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.node import Node

        self._command_name = command_name
        self._lin = 0.0
        self._ang = 0.0

        if not rclpy.ok():
            rclpy.init()

        outer = self

        class _TeleopSubscriber(Node):
            def __init__(self) -> None:
                super().__init__("twip_teleop_bridge")
                self.create_subscription(Twist, topic, self._on_twist, 10)

            def _on_twist(self, msg: Twist) -> None:
                outer._lin = msg.linear.x
                outer._ang = msg.angular.z

        self._node = _TeleopSubscriber()

    def spin(self) -> None:
        """Process any pending ROS 2 messages without blocking."""
        import rclpy

        rclpy.spin_once(self._node, timeout_sec=0.0)

    def apply(self, env: "ManagerBasedRLEnv") -> None:
        """Spin once, then overwrite the ``base_velocity`` command with the latest Twist."""
        self.spin()
        term = env.command_manager.get_term(self._command_name)
        term.vel_command_b[:, 0] = 0.0
        term.vel_command_b[:, 1] = self._lin
        term.vel_command_b[:, 2] = self._ang

    def close(self) -> None:
        self._node.destroy_node()
