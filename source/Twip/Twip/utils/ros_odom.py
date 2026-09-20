# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from Twip.tasks.manager_based.twip.mdp.observations import WheelImuVelocityKalmanFilter

# The sim/policy body frame convention is X=lateral (wheel axle), Y=forward, Z=up -- not
# REP-103 (X=forward). ROS's `base_link` is defined in urdf/robot_core.xacro as a bare virtual
# root, related to `chassis_link` (which *is* in the native sim convention) by a fixed
# `chassis_joint` with `rpy="0 0 <CHASSIS_YAW_OFFSET_RAD>"`. This constant must always match
# that xacro value exactly -- it's what lets this publisher re-express the sim's native-frame
# orientation (`kf.q_wb`) as `base_link`'s REP-103-facing orientation before publishing.
#
# Sign is genuinely ambiguous without empirical testing (see the plan / xacro comment): verify
# by commanding a small sustained +linear.x via /cmd_vel and confirming in rviz2 that
# base_link's drawn +X axis points the direction the robot actually drives; flip the sign here
# *and* in the xacro together if not.
CHASSIS_YAW_OFFSET_RAD = math.pi / 2


class OdomPublisher:
    """Publishes ``nav_msgs/Odometry`` + broadcasts ``odom -> base_link`` TF from the same
    wheel+IMU Kalman filter/orientation estimate already computed elsewhere (the policy's own
    observations in the gym-based scripts via ``mdp.kalman_body_lin_vel``, or the standalone
    launcher's own instance -- see ``mdp.observations.get_kalman_filter`` for the gym-based
    lookup). Nothing is recomputed here -- this just reads the given filter's current state.

    Body-frame forward speed (index 0 of the filter's state, see ``WheelImuVelocityKalmanFilter``)
    is projected into world-frame (x, y) using a **yaw-only** rotation of the filter's estimated
    orientation, not the full (pitch/roll-including) orientation -- TWIP pitches continuously as
    part of normal balancing, and rotating by the full orientation would project part of the
    forward speed onto world Z, shrinking the XY component by roughly cos(pitch): a systematic,
    acceleration-correlated odometry error rather than ordinary drift. The full orientation is
    still used for the published pose/TF orientation field (after the fixed
    ``CHASSIS_YAW_OFFSET_RAD`` correction, see above), which should reflect the robot's real
    (pitched) attitude in ``base_link``'s (REP-103) convention rather than the sim's native one.

    Single-environment only (mirrors the deployment script's ``--num_envs 1`` requirement --
    world-frame dead-reckoning odometry isn't meaningful batched across parallel envs).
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
        # -CHASSIS_YAW_OFFSET_RAD: chassis_joint's rpy is chassis_link's orientation relative
        # to base_link (child relative to parent), so undoing it to express a chassis-frame
        # quantity in base_link's frame requires the inverse rotation. See CHASSIS_YAW_OFFSET_RAD.
        self._q_correction = None  # lazily built on first publish() call (needs a torch device)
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

    def publish(self, kf: "WheelImuVelocityKalmanFilter", dt: float, yaw_rate: float) -> None:
        """kf: the Kalman filter/orientation estimator instance to read from. dt: seconds since
        the last publish() call. yaw_rate: raw IMU angular velocity about Z (body frame), for
        the published twist -- not recomputed here, since it's not something the Kalman filter
        itself estimates (only gravity-compensated forward/vertical velocity is)."""
        if self._q_correction is None:
            self._q_correction = math_utils.quat_from_angle_axis(
                torch.tensor([-CHASSIS_YAW_OFFSET_RAD], device=kf.q_wb.device),
                torch.tensor([[0.0, 0.0, 1.0]], device=kf.q_wb.device),
            )

        v_y = kf.x[0, 0].item()
        q_wb = kf.q_wb[:1]

        body_vec = torch.zeros(1, 3, device=q_wb.device)
        body_vec[0, 1] = v_y
        world_vec = math_utils.quat_apply_yaw(q_wb, body_vec)[0]

        self._x += world_vec[0].item() * dt
        self._y += world_vec[1].item() * dt

        q_base_link = math_utils.quat_mul(q_wb, self._q_correction)
        qx, qy, qz, qw = (v.item() for v in q_base_link[0])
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
        odom.twist.twist.linear.x = v_y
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
