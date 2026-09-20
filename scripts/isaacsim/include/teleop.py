# SPDX-License-Identifier: BSD-3-Clause

"""Minimal ROS2 /cmd_vel subscriber. Stores the latest linear.x and angular.z as
linear_x/angular_z attributes, updated non-blocking via spin().

Must be constructed after the isaacsim.ros2.bridge extension has been enabled, since rclpy
here is the Omniverse-compiled build that extension provides, not the system rclpy.

The node is spun by its own executor rather than ``rclpy.spin_once(node)``: that shares one
global executor across every node in the process, and another node with a constantly-ready
subscription (e.g. ``Twip.utils.sim_time``'s /clock reader against a 60 Hz /clock publisher)
starves this one -- /cmd_vel messages were mostly never delivered.
"""


class TwistSubscriber:
    def __init__(self, topic: str = "/cmd_vel"):
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node

        self.linear_x = 0.0
        self.angular_z = 0.0

        if not rclpy.ok():
            rclpy.init()

        outer = self

        class _Subscriber(Node):
            def __init__(self) -> None:
                super().__init__("twip_isaacsim_teleop_bridge")
                # depth 1: only the latest command matters, so a slow control loop never
                # works through a backlog of stale ones.
                self.create_subscription(Twist, topic, self._on_twist, 1)

            def _on_twist(self, msg: Twist) -> None:
                outer.linear_x = msg.linear.x
                outer.angular_z = msg.angular.z

        self._node = _Subscriber()
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)

    def spin(self) -> None:
        """Process any pending ROS 2 messages without blocking."""
        self._executor.spin_once(timeout_sec=0.0)

    def close(self) -> None:
        self._executor.remove_node(self._node)
        self._node.destroy_node()
