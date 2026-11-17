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
    commanded forward speed (command index 0, base_link x) and ``angular.z`` -> the yaw-rate
    reference. With the command term's heading hold on, the yaw rate is the reference for the
    heading-hold law (the commanded yaw rate then also corrects heading drift), as the deployed
    twip_policy does; otherwise it is the commanded yaw rate itself. The term's own random
    resampling is suppressed while teleoperating.

    With ``normalized=True`` the Twist fields are read as stick deflections in [-1, 1] and scaled
    onto the command term's ``ranges`` (``lin_vel_x`` for ``linear.x``, ``ang_vel_z`` for
    ``angular.z``): +1 gives the range maximum, -1 the minimum, 0 gives 0, so a range like
    (-0.5, 1.0) still stops at 0. Inputs outside [-1, 1] are clipped. The ranges are read every
    step, so they follow whatever the env cfg (e.g. ``TwipEnvCfg_PLAY``) sets. With
    ``normalized=False`` the fields are used as m/s and rad/s as given (e.g. from Nav2).

    Must be constructed after the ``isaacsim.ros2.bridge`` extension has been enabled
    (which itself requires a live ``SimulationApp``), since ``rclpy`` here is the
    Omniverse-compiled build provided by that extension, not the system ``rclpy``.
    """

    def __init__(self, topic: str = "/cmd_vel", command_name: str = "base_velocity", normalized: bool = False):
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.node import Node

        self._command_name = command_name
        self._normalized = normalized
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

    @staticmethod
    def _scale(value: float, value_range: tuple[float, float]) -> float:
        """Map a deflection in [-1, 1] onto (min, max): positive side to max, negative side to min."""
        value = max(-1.0, min(1.0, value))
        lo, hi = value_range
        return value * hi if value >= 0.0 else -value * lo

    def apply(self, env: "ManagerBasedRLEnv") -> None:
        """Spin once, then overwrite the ``base_velocity`` command with the latest Twist."""
        self.spin()
        term = env.command_manager.get_term(self._command_name)
        lin, ang = self._lin, self._ang
        if self._normalized:
            lin = self._scale(lin, term.cfg.ranges.lin_vel_x)
            ang = self._scale(ang, term.cfg.ranges.ang_vel_z)
        term.time_left[:] = 1.0e9  # never resample a random command
        term.is_standing_env[:] = False
        term.vel_command_b[:, 0] = lin
        term.vel_command_b[:, 1] = 0.0
        if hasattr(term, "ang_vel_ref"):
            # TwipVelocityCommand: the yaw rate feeds the heading-hold law when it is on
            term.ang_vel_ref[:] = ang
            if not term.cfg.heading_hold:
                term.vel_command_b[:, 2] = ang
        else:
            # stock UniformVelocityCommand: stop heading control from overwriting the yaw rate
            if hasattr(term, "is_heading_env"):
                term.is_heading_env[:] = False
            term.vel_command_b[:, 2] = ang

    def close(self) -> None:
        self._node.destroy_node()
