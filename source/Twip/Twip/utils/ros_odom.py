# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class OdomPublisher:
    """Publishes ``nav_msgs/Odometry`` + broadcasts ``odom -> base_link`` TF from the same
    wheel+IMU Kalman filter already computed for the policy's own observations (see
    ``mdp.kalman_body_lin_vel`` / ``mdp.observations._get_kalman_filter``, which caches the
    filter on the env as ``env._wheel_imu_kalman_filter__<cache_key>``). Nothing is
    recomputed -- this just reads that filter's state each step, so it must be called only
    after the observation manager has already run at least once (i.e. after ``env.reset()``).

    Body-frame forward speed (index 0 of the filter's state, see ``WheelImuVelocityKalmanFilter``)
    is projected into world-frame (x, y) using a **yaw-only** rotation of the filter's estimated
    orientation, not the full (pitch/roll-including) orientation -- TWIP pitches continuously as
    part of normal balancing, and rotating by the full orientation would project part of the
    forward speed onto world Z, shrinking the XY component by roughly cos(pitch): a systematic,
    acceleration-correlated odometry error rather than ordinary drift. The full orientation is
    still used for the published pose/TF orientation field, which should reflect the robot's
    real (pitched) attitude.

    Single-environment only (mirrors the deployment script's ``--num_envs 1`` requirement --
    world-frame dead-reckoning odometry isn't meaningful batched across parallel envs).
    """

    def __init__(
        self,
        odom_topic: str = "/odom",
        odom_frame: str = "odom",
        base_frame: str = "base_link",
        imu_name: str = "imu",
        kalman_cache_key: str = "robot_imu",
    ):
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from tf2_ros import TransformBroadcaster

        self._Odometry = Odometry
        self._odom_frame = odom_frame
        self._base_frame = base_frame
        self._imu_name = imu_name
        self._kalman_attr = f"_wheel_imu_kalman_filter__{kalman_cache_key}"
        self._x = 0.0
        self._y = 0.0

        if not rclpy.ok():
            rclpy.init()

        self._node = Node("twip_odom_publisher")
        self._odom_pub = self._node.create_publisher(Odometry, odom_topic, 10)
        self._tf_broadcaster = TransformBroadcaster(self._node)

    def publish(self, env: "ManagerBasedRLEnv") -> None:
        from geometry_msgs.msg import TransformStamped

        kf = getattr(env, self._kalman_attr, None)
        if kf is None:
            # observation term hasn't run yet (e.g. called before the first env.reset())
            return

        v_y = kf.x[0, 0].item()
        q_wb = kf.q_wb[:1]

        body_vec = torch.zeros(1, 3, device=q_wb.device)
        body_vec[0, 1] = v_y
        world_vec = math_utils.quat_apply_yaw(q_wb, body_vec)[0]

        dt = env.step_dt
        self._x += world_vec[0].item() * dt
        self._y += world_vec[1].item() * dt

        yaw_rate = env.scene[self._imu_name].data.ang_vel_b.torch[0, 2].item()
        qx, qy, qz, qw = (v.item() for v in q_wb[0])

        stamp = self._node.get_clock().now().to_msg()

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
