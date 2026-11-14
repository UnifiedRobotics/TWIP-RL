# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils


class OdomPublisher:
    """Publishes ``nav_msgs/Odometry`` + broadcasts ``odom -> base_link`` TF from the robot's own
    sensing, as the deployed state estimator does: the Kalman-filtered forward speed
    (``mdp.find_lin_vel_estimator``) and the IMU orientation. Both are already in base_link
    axes (X forward, Y left, Z up), so no frame correction is needed. Nothing is recomputed here.

    Forward speed is projected into world-frame (x, y) using a **yaw-only** rotation of the IMU
    orientation, not the full (pitch/roll-including) one -- the TWIP pitches continuously while
    balancing, and the full rotation would project part of the forward speed onto world Z,
    shrinking the XY component by roughly cos(pitch). The full orientation is still published as
    the pose/TF orientation.

    Single-environment only (world-frame dead-reckoning odometry isn't meaningful batched across
    parallel envs).
    """

    def __init__(
        self,
        odom_topic: str = "/odom",
        odom_frame: str = "odom",
        base_frame: str = "base_link",
    ):
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from tf2_ros import TransformBroadcaster

        self._Odometry = Odometry
        self._odom_frame = odom_frame
        self._base_frame = base_frame
        self._x = 0.0
        self._y = 0.0
        # Cached (qx, qy, qz, qw) from the most recent publish() call, for broadcast_tf() to
        # re-stamp without recomputing the pose estimate itself.
        self._last_orientation = None

        if not rclpy.ok():
            rclpy.init()

        self._node = Node("twip_odom_publisher")
        self._odom_pub = self._node.create_publisher(Odometry, odom_topic, 10)
        self._tf_broadcaster = TransformBroadcaster(self._node)

    @property
    def position(self) -> tuple[float, float]:
        """The dead-reckoned (x, y) position this publisher has integrated so far, in the
        ``odom_frame``. Exposed so other bridges can share the same translation instead of
        independently re-integrating it and drifting apart.
        """
        return self._x, self._y

    def publish(self, v_x: float, q_wb: torch.Tensor, yaw_rate: float, dt: float) -> None:
        """v_x: Kalman forward speed [m/s]. q_wb: IMU orientation, body -> world, XYZW, shape (1, 4).
        yaw_rate: IMU yaw rate [rad/s]. dt: seconds since the last publish()."""

        body_vec = torch.zeros(1, 3, device=q_wb.device)
        body_vec[0, 0] = v_x
        world_vec = math_utils.quat_apply_yaw(q_wb, body_vec)[0]

        self._x += world_vec[0].item() * dt
        self._y += world_vec[1].item() * dt

        qx, qy, qz, qw = (v.item() for v in q_wb[0])
        self._last_orientation = (qx, qy, qz, qw)

        from Twip.utils.sim_time import stamp_now

        stamp = stamp_now()

        odom = self._Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self._odom_frame
        odom.child_frame_id = self._base_frame
        odom.pose.pose.position.x = self._x
        odom.pose.pose.position.y = self._y
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = v_x
        odom.twist.twist.angular.z = yaw_rate
        self._odom_pub.publish(odom)

        self._send_tf(stamp)

    def broadcast_tf(self) -> None:
        """Re-broadcasts odom -> base_link TF using the pose from the most recent publish()
        call, but a freshly-pumped timestamp -- no new state is computed (position/orientation
        only actually change once per publish() call, when a fresh Kalman filter estimate is
        available). Call this more often than publish() (e.g. once per
        simulation_app.update() call, not just once per control step) so TF's timestamp keeps
        tracking the sim clock closely instead of lagging behind the control loop's own
        (comparatively expensive) per-step work. No-op if publish() hasn't run yet.
        """
        if self._last_orientation is None:
            return

        from Twip.utils.sim_time import stamp_now

        self._send_tf(stamp_now())

    def _send_tf(self, stamp) -> None:
        from geometry_msgs.msg import TransformStamped

        qx, qy, qz, qw = self._last_orientation
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self._odom_frame
        tf.child_frame_id = self._base_frame
        tf.transform.translation.x = self._x
        tf.transform.translation.y = self._y
        tf.transform.translation.z = 0.0
        tf.transform.rotation.x = qx
        tf.transform.rotation.y = qy
        tf.transform.rotation.z = qz
        tf.transform.rotation.w = qw
        self._tf_broadcaster.sendTransform(tf)

    def close(self) -> None:
        self._node.destroy_node()
