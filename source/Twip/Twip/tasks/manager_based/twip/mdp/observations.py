from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.sensors import Imu


class ImuOrientationEstimator:
    """Batched on-line orientation estimator used by the wheel+IMU Kalman filter.

    Body-frame convention (matches the TWIP articulation root and the IMU link, which
    shares the body link's orientation with zero offset):
        X : lateral  (wheel axle)
        Y : forward  (direction of travel)
        Z : up       (vertical; nonzero rate when the pendulum body tilts)

    Tilt (roll/pitch) is initialized from the accelerometer at reset (assuming the robot
    is briefly stationary) and then propagated on-line by integrating the gyroscope. No
    simulator ground-truth orientation is used. Yaw is unobservable from gravity alone and
    is left at whatever the gyro integration accumulates from the zero-yaw initial guess.
    """

    def __init__(self, num_envs: int, device: str):
        self.num_envs = num_envs
        self.device = device

        # Quaternion convention in Isaac Lab 3.x: XYZW.
        # q_wb rotates a vector from the IMU/body frame into the world frame.
        self.q_wb = torch.zeros(num_envs, 4, device=device, dtype=torch.float32)
        self.q_wb[:, 3] = 1.0  # identity quaternion in XYZW

        self.orientation_initialized = torch.zeros(num_envs, device=device, dtype=torch.bool)

        # World gravity (Z-up) and its unit direction.
        self.gravity_w = torch.tensor([0.0, 0.0, -9.81], device=device, dtype=torch.float32)
        self.gravity_dir_w = torch.tensor([0.0, 0.0, -1.0], device=device, dtype=torch.float32)

    def reset(self, env_ids: torch.Tensor | None = None):
        """Reset the orientation estimate for the given environments (all, if None)."""

        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        self.q_wb[env_ids] = 0.0
        self.q_wb[env_ids, 3] = 1.0
        self.orientation_initialized[env_ids] = False

    def _quat_from_two_vectors(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Shortest-arc quaternion (XYZW) that rotates unit vector `a` onto unit vector `b`."""

        cross = torch.linalg.cross(a, b, dim=-1)
        dot = (a * b).sum(dim=-1, keepdim=True)

        q = torch.cat([cross, 1.0 + dot], dim=-1)
        q_norm = torch.linalg.norm(q, dim=-1, keepdim=True)

        # `a` and `b` are (nearly) antiparallel: fall back to a 180-degree turn about
        # any axis orthogonal to `a` (the cross-product formula is degenerate here).
        degenerate = q_norm.squeeze(-1) < 1e-6

        if torch.any(degenerate):
            a_deg = a[degenerate]

            world_x = torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=torch.float32)
            world_y = torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=torch.float32)

            reference = torch.where(
                torch.abs(a_deg[:, 0:1]) < 0.9,
                world_x.expand_as(a_deg),
                world_y.expand_as(a_deg),
            )

            axis = torch.linalg.cross(a_deg, reference, dim=-1)
            axis = axis / torch.linalg.norm(axis, dim=-1, keepdim=True).clamp_min(1e-8)

            q[degenerate] = torch.cat([axis, torch.zeros_like(axis[:, :1])], dim=-1)
            q_norm[degenerate] = torch.linalg.norm(q[degenerate], dim=-1, keepdim=True)

        return q / q_norm.clamp_min(1e-8)

    def initialize_orientation_from_accel(self, accel_b: torch.Tensor, env_ids: torch.Tensor):
        """Initialize tilt (roll/pitch) from the accelerometer.

        Assumes the robot is approximately stationary at reset, so the accelerometer
        measures proper acceleration f ≈ -g_b: it points opposite to gravity expressed
        in the body frame, i.e. along body "up".

        We solve for the shortest rotation q_wb that maps the measured body-up
        direction onto world-up. This fixes roll & pitch; yaw is unobservable from
        gravity alone and is implicitly left at zero by picking the minimal rotation.
        """

        accel = accel_b[env_ids]
        accel_norm = torch.linalg.norm(accel, dim=-1, keepdim=True).clamp_min(1e-6)
        up_b = accel / accel_norm

        up_w = (-self.gravity_dir_w).unsqueeze(0).expand_as(up_b)

        self.q_wb[env_ids] = self._quat_from_two_vectors(up_b, up_w)
        self.orientation_initialized[env_ids] = True

    def integrate_gyro(self, gyro_b: torch.Tensor, dt: float, env_ids: torch.Tensor):
        """Integrate angular velocity to update the IMU/body orientation estimate."""

        q = self.q_wb[env_ids]
        omega = gyro_b[env_ids]

        omega_norm = torch.linalg.norm(omega, dim=-1, keepdim=True)
        theta = omega_norm * dt
        axis = omega / omega_norm.clamp_min(1e-8)

        half_theta = 0.5 * theta
        dq = torch.cat([axis * torch.sin(half_theta), torch.cos(half_theta)], dim=-1)

        q_new = math_utils.quat_mul(q, dq)  # q_new = q * dq
        self.q_wb[env_ids] = q_new / torch.linalg.norm(q_new, dim=-1, keepdim=True).clamp_min(1e-8)

    def compensate_gravity(self, accel_b: torch.Tensor) -> torch.Tensor:
        """Convert proper acceleration into kinematic linear acceleration.

        Isaac Lab's IMU gives proper acceleration f = a - g, so a = f + g, where g is
        gravity expressed in the IMU/body frame.
        """

        gravity_w = self.gravity_w.unsqueeze(0).expand(self.num_envs, -1)
        gravity_b = math_utils.quat_apply_inverse(self.q_wb, gravity_w)

        return accel_b + gravity_b

    def tilt_angle(self) -> torch.Tensor:
        """Angle (radians, per env) between the body's "up" axis and world-up, derived
        from this estimator's own on-line orientation estimate.

        Matches ``isaaclab.envs.mdp.terminations.bad_orientation``'s exact formula
        (``acos(-projected_gravity_b.z).abs()``), but sourced from ``q_wb`` here instead
        of simulator ground truth -- consistent with this class never using privileged
        state. Intended for callers (e.g. the standalone deployment scripts, which have
        no ``ManagerBasedRLEnv`` to auto-reset on a fall) to detect a fall themselves and
        call :meth:`reset` -- see ``kalman_body_lin_vel`` below for the gym-based
        equivalent, which resets on every ``episode_length_buf == 0``.
        """

        gravity_dir_w = self.gravity_dir_w.unsqueeze(0).expand(self.num_envs, -1)
        projected_gravity_b = math_utils.quat_apply_inverse(self.q_wb, gravity_dir_w)
        return torch.acos(-projected_gravity_b[:, 2]).abs()

    def step_orientation(self, accel_b: torch.Tensor, gyro_b: torch.Tensor, dt: float) -> torch.Tensor:
        """Advance the orientation estimate by one control step and return the
        gravity-compensated (kinematic) body-frame linear acceleration.

        Initializes tilt from the accelerometer for any environment whose orientation
        hasn't been initialized yet (i.e. environments just reset).
        """

        all_ids = torch.arange(self.num_envs, device=self.device)

        uninitialized = ~self.orientation_initialized
        if torch.any(uninitialized):
            self.initialize_orientation_from_accel(accel_b, all_ids[uninitialized])

        self.integrate_gyro(gyro_b, dt, all_ids)

        return self.compensate_gravity(accel_b)


class WheelImuVelocityKalmanFilter(ImuOrientationEstimator):
    """Batched Kalman filter estimating TWIP body-frame velocity from wheel + IMU sensors.

    Sensor fusion:
        - Wheel encoders give the mean wheel-surface speed, a noisy but drift-free
          measurement of forward velocity (v_y). There is no equivalent direct sensor
          for vertical velocity (v_z).
        - The IMU accelerometer is gravity-compensated (using an internally integrated
          gyro orientation, see `ImuOrientationEstimator`) and integrated to predict both
          v_y and v_z. This channel is accurate short-term but drifts, so an accelerometer
          bias is estimated for each axis.

    State (per environment):
        x = [v_y, v_z, b_ay, b_az]
            v_y  : forward velocity (corrected by the wheel measurement)
            v_z  : vertical velocity (open-loop; propagated by the IMU only)
            b_ay : forward-axis accelerometer bias
            b_az : vertical-axis accelerometer bias

    The wheel encoder only measures v_y, i.e. the measurement model is the fixed
    row-vector H = [1, 0, 0, 0]; the correct step below is hand-specialized to that
    (rather than a generic H @ P matmul) since it never changes.
    """

    NUM_STATES = 4

    def __init__(
        self,
        num_envs: int,
        device: str,
        process_noise_velocity: float = 0.05,
        process_noise_bias: float = 0.001,
        measurement_noise: float = 0.05,
    ):
        super().__init__(num_envs, device)

        self.measurement_noise = measurement_noise

        self.x = torch.zeros(num_envs, self.NUM_STATES, device=device, dtype=torch.float32)

        self._P_init = torch.eye(self.NUM_STATES, device=device, dtype=torch.float32)
        self.P = self._P_init.unsqueeze(0).repeat(num_envs, 1, 1)

        self._I = torch.eye(self.NUM_STATES, device=device, dtype=torch.float32)
        self.Q = torch.diag(
            torch.tensor(
                [process_noise_velocity, process_noise_velocity, process_noise_bias, process_noise_bias],
                device=device,
                dtype=torch.float32,
            )
        )

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        super().reset(env_ids)

        self.x[env_ids] = 0.0
        self.P[env_ids] = self._P_init

    def kalman_update(
        self,
        acceleration_yz: torch.Tensor,
        wheel_velocity: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """Run one predict + correct step.

        Args:
            acceleration_yz: Gravity-compensated body-frame [a_y, a_z]. Shape (N, 2).
            wheel_velocity: Mean wheel-surface forward speed. Shape (N,).
            dt: Time since the last update [s].

        Returns:
            Updated [v_y, v_z] estimate. Shape (N, 2).
        """

        # Predict: propagate velocity via bias-corrected acceleration.
        accel_bias = self.x[:, 2:4]
        self.x[:, 0:2] = self.x[:, 0:2] + (acceleration_yz - accel_bias) * dt

        F = self._I.clone()
        F[0, 2] = -dt
        F[1, 3] = -dt

        # F, Q are shared across the batch; matmul broadcasts them against self.P (N, 4, 4).
        self.P = F @ self.P @ F.T + self.Q

        # Correct: wheel encoder measures v_y = x[0] only, i.e. H = [1, 0, 0, 0].
        # So H @ P is just P's first row/column, and no explicit H tensor is needed.
        S = self.P[:, 0, 0] + self.measurement_noise
        K = self.P[:, :, 0] / S.unsqueeze(-1)  # Kalman gain, shape (N, 4)

        innovation = wheel_velocity - self.x[:, 0]
        self.x = self.x + K * innovation.unsqueeze(-1)

        # Joseph-form covariance update (numerically more stable than (I-KH)P), specialized
        # to H = [1, 0, 0, 0]: (I - KH) is the identity with its first column replaced by
        # (e_0 - K), so K @ H reduces to placing K in the first column of a zero matrix.
        KH = torch.zeros_like(self.P)
        KH[:, :, 0] = K
        IKH = self._I - KH

        self.P = IKH @ self.P @ IKH.transpose(1, 2) + self.measurement_noise * (K.unsqueeze(-1) @ K.unsqueeze(-2))

        return self.x[:, 0:2]

    def update(
        self,
        accel_b: torch.Tensor,
        gyro_b: torch.Tensor,
        wheel_velocity: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """Run the full estimator (orientation + Kalman filter) for one control step.

        Args:
            accel_b: Raw IMU proper acceleration, body frame. Shape (N, 3).
            gyro_b: Raw IMU angular velocity, body frame. Shape (N, 3).
            wheel_velocity: Mean wheel-surface forward speed. Shape (N,).
            dt: Time since the last update [s].

        Returns:
            [v_y, v_z] body-frame velocity estimate. Shape (N, 2).
        """

        linear_acc_b = self.step_orientation(accel_b, gyro_b, dt)

        return self.kalman_update(
            acceleration_yz=linear_acc_b[:, 1:3],
            wheel_velocity=wheel_velocity,
            dt=dt,
        )


# =================================================================
# Observation-manager entry point
# =================================================================


def _get_kalman_filter(
    env: ManagerBasedEnv,
    cache_key: str,
    process_noise_velocity: float,
    process_noise_bias: float,
    measurement_noise: float,
) -> WheelImuVelocityKalmanFilter:
    """Lazily create (and cache on `env`) the per-environment-set Kalman filter."""

    attr_name = f"_wheel_imu_kalman_filter__{cache_key}"
    kf: WheelImuVelocityKalmanFilter | None = getattr(env, attr_name, None)

    if kf is None:
        kf = WheelImuVelocityKalmanFilter(
            num_envs=env.num_envs,
            device=env.device,
            process_noise_velocity=process_noise_velocity,
            process_noise_bias=process_noise_bias,
            measurement_noise=measurement_noise,
        )
        setattr(env, attr_name, kf)

    return kf


def get_kalman_filter(env: ManagerBasedEnv, cache_key: str) -> WheelImuVelocityKalmanFilter | None:
    """Read-only lookup of the Kalman filter `kalman_body_lin_vel` lazily creates and caches on
    `env` (as `_wheel_imu_kalman_filter__<cache_key>`), for any ROS bridge that needs the same
    orientation/velocity estimate (e.g. `Twip.utils.ros_odom.OdomPublisher`) without duplicating
    that attribute-name convention or triggering creation itself. Returns None before the
    observation term has run at least once (e.g. before the first `env.reset()`).
    """
    return getattr(env, f"_wheel_imu_kalman_filter__{cache_key}", None)


def kalman_body_lin_vel(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=["left_wheel_joint", "right_wheel_joint"]
    ),
    imu_cfg: SceneEntityCfg = SceneEntityCfg("imu"),
    wheel_radius: float = 0.05,
    process_noise_velocity: float = 0.05,
    process_noise_bias: float = 0.001,
    measurement_noise: float = 0.05,
) -> torch.Tensor:
    """Kalman-filtered body-frame velocity, fusing wheel odometry with IMU accelerometer integration.

    This replaces simulator ground truth with a sensor-fusion estimate suitable for
    sim-to-real transfer: only wheel joint velocities and IMU (accelerometer +
    gyroscope) readings are used.

    Args:
        env: The environment.
        asset_cfg: The robot entity; `joint_names`/`joint_ids` select the drive wheels.
        imu_cfg: The IMU sensor entity.
        wheel_radius: Wheel radius [m], used to convert wheel angular velocity into a
            linear forward-speed measurement.
        process_noise_velocity: Kalman filter process noise for v_y, v_z.
        process_noise_bias: Kalman filter process noise for the accelerometer biases.
        measurement_noise: Kalman filter measurement noise for the wheel velocity.

    Returns:
        Estimated body-frame [v_y (forward), v_z (vertical)] velocity. Shape (num_envs, 2).
    """

    kf = _get_kalman_filter(
        env,
        cache_key=f"{asset_cfg.name}_{imu_cfg.name}",
        process_noise_velocity=process_noise_velocity,
        process_noise_bias=process_noise_bias,
        measurement_noise=measurement_noise,
    )

    # An observation call with episode_length_buf == 0 is the first observation after
    # a reset (episode_length_buf is zeroed on reset, before observations are computed,
    # and incremented only on the subsequent step), so this reliably (re)initializes
    # exactly the environments that were just reset -- no separate event term needed.
    reset_env_ids = (env.episode_length_buf == 0).nonzero(as_tuple=False).squeeze(-1)
    if reset_env_ids.numel() > 0:
        kf.reset(reset_env_ids)

    robot: Articulation = env.scene[asset_cfg.name]
    imu: Imu = env.scene[imu_cfg.name]

    wheel_joint_vel = robot.data.joint_vel.torch[:, asset_cfg.joint_ids]
    # Both wheel joints' physics:axis resolve to the same +X (lateral) direction in the
    # chassis frame (see twip.usd, left/right_wheel_joint localRot0). For a wheel rolling
    # without slip, v_center = omega * radius * (axis x up); with axis=+X and up=+Z, that
    # direction is -Y, so a positive joint velocity rolls the robot *backward*. Negate to
    # get a +Y-forward-positive measurement, matching root_lin_vel_b's convention.
    wheel_velocity = -wheel_joint_vel.mean(dim=-1) * wheel_radius

    return kf.update(
        accel_b=imu.data.lin_acc_b.torch,
        gyro_b=imu.data.ang_vel_b.torch,
        wheel_velocity=wheel_velocity,
        dt=env.step_dt,
    )
