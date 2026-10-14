from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils import math as math_utils
from isaaclab.utils.buffers import DelayBuffer

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.sensors import Imu


def wheel_forward_speed(wheel_joint_vel_mean: torch.Tensor, gyro_x: torch.Tensor, wheel_radius: float) -> torch.Tensor:
    """Axle (chassis origin) forward speed from the wheels, including the body's pitch rate.

    The wheel joint velocity is relative to the chassis, so the wheels' rolling rate is
    ``joint_vel + omega_x`` (both about the +X axle). A positive rolling rate about +X moves the
    axle along -Y (backward), hence the sign.
    """
    return -(wheel_joint_vel_mean + gyro_x) * wheel_radius


def imu_motion_acceleration(
    q_wb: torch.Tensor,
    gyro_b: torch.Tensor,
    gyro_dot_b: torch.Tensor,
    v_fwd: torch.Tensor,
    v_fwd_dot: torch.Tensor,
    imu_offset_b: torch.Tensor,
    forward: bool = True,
    turn: bool = True,
    lever_arm: bool = True,
) -> torch.Tensor:
    """Kinematic (non-gravity) acceleration at the IMU predicted from wheel odometry + gyro, body frame.

    Rolling without slip on flat ground, the axle moves horizontally along the heading h_w (body
    forward projected onto the ground) at the wheel speed v_fwd, so its world acceleration is

        a_axle_w = v_fwd_dot * h_w                   (forward)
                 + v_fwd * yaw_rate * (z_w x h_w)    (turn: centripetal)

    and the IMU, at `imu_offset_b` from the axle on the rigid body, adds

        a_lever_b = gyro_dot x r + gyro x (gyro x r)   (lever arm: pitching/yawing body).

    Subtracting this from the accelerometer leaves (mostly) gravity, which is what the tilt
    correction needs. The flags select terms for ablation. Shapes: (N, 4) / (N, 3) / (N,).
    """

    acc_b = torch.zeros_like(gyro_b)
    if forward or turn:
        n = q_wb.shape[0]
        fwd_b = torch.tensor([0.0, 1.0, 0.0], device=q_wb.device, dtype=q_wb.dtype).expand(n, -1)
        h_w = math_utils.quat_apply(q_wb, fwd_b)
        h_w = torch.cat([h_w[:, :2], torch.zeros_like(h_w[:, 2:])], dim=-1)
        h_w = h_w / torch.linalg.norm(h_w, dim=-1, keepdim=True).clamp_min(1e-6)
        acc_w = torch.zeros_like(h_w)
        if forward:
            acc_w = acc_w + v_fwd_dot.unsqueeze(-1) * h_w
        if turn:
            yaw_rate = math_utils.quat_apply(q_wb, gyro_b)[:, 2]
            z_cross_h = torch.stack([-h_w[:, 1], h_w[:, 0], torch.zeros_like(h_w[:, 0])], dim=-1)
            acc_w = acc_w + (v_fwd * yaw_rate).unsqueeze(-1) * z_cross_h
        acc_b = acc_b + math_utils.quat_apply_inverse(q_wb, acc_w)
    if lever_arm:
        r = imu_offset_b.expand_as(gyro_b)
        acc_b = acc_b + torch.linalg.cross(gyro_dot_b, r, dim=-1)
        acc_b = acc_b + torch.linalg.cross(gyro_b, torch.linalg.cross(gyro_b, r, dim=-1), dim=-1)
    return acc_b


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

    Optional accelerometer tilt correction (Mahony complementary filter), ported from the
    deployed estimator (TWIP-ROS2 twip_state_estimator/estimation.py, `OrientationEstimator`).
    Each integration step nudges the gyro rate by ``tilt_kp * e`` with
    e = up_measured x up_estimated (both body-frame unit vectors, up_measured = normalized
    proper acceleration), pulling the estimated "up" toward the accelerometer's with time
    constant ~1 / tilt_kp seconds. ``bias_ki`` also learns a constant gyro bias from the same
    error. Steps whose accelerometer magnitude is more than ``accel_gate`` m/s^2 away from g
    skip the correction. The defaults (all off) keep the estimator identical to the one the
    2026-09-04 checkpoint was trained on, which verify_kf_parity.py checks.

    The correction can also be given the robot's own (non-gravity) acceleration at the IMU
    (``motion_acc_b``, see :func:`imu_motion_acceleration`): it is subtracted from the
    accelerometer before the tilt error and the gate are computed, so accelerating no longer
    looks like tilting.
    """

    def __init__(
        self,
        num_envs: int,
        device: str,
        tilt_kp: float = 0.0,
        bias_ki: float = 0.0,
        accel_gate: float = 2.0,
    ):
        self.num_envs = num_envs
        self.device = device
        self.tilt_kp = float(tilt_kp)
        self.bias_ki = float(bias_ki)
        self.accel_gate = float(accel_gate)

        # Quaternion convention in Isaac Lab 3.x: XYZW.
        # q_wb rotates a vector from the IMU/body frame into the world frame.
        self.q_wb = torch.zeros(num_envs, 4, device=device, dtype=torch.float32)
        self.q_wb[:, 3] = 1.0  # identity quaternion in XYZW

        self.orientation_initialized = torch.zeros(num_envs, device=device, dtype=torch.bool)

        # World gravity (Z-up) and its unit direction.
        self.gravity_w = torch.tensor([0.0, 0.0, -9.81], device=device, dtype=torch.float32)
        self.gravity_dir_w = torch.tensor([0.0, 0.0, -1.0], device=device, dtype=torch.float32)

        # Learned gyro bias (bias_ki > 0). Not cleared by reset(): a bias is a sensor property.
        self.gyro_bias = torch.zeros(num_envs, 3, device=device, dtype=torch.float32)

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

    def _corrected_rate(
        self,
        gyro_b: torch.Tensor,
        accel_b: torch.Tensor,
        dt: float,
        env_ids: torch.Tensor,
        motion_acc_b: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mahony correction of the gyro rate toward the accelerometer's tilt (see class doc).

        `gyro_b`, `accel_b` and `motion_acc_b` are already indexed by `env_ids`.
        """

        if motion_acc_b is not None:
            accel_b = accel_b - motion_acc_b
        accel_norm = torch.linalg.norm(accel_b, dim=-1, keepdim=True)
        gravity_norm = torch.linalg.norm(self.gravity_w)
        use_accel = (torch.abs(accel_norm - gravity_norm) <= self.accel_gate) & (accel_norm >= 1e-6)

        up_w = (-self.gravity_dir_w).unsqueeze(0).expand(len(env_ids), -1)
        up_b = math_utils.quat_apply_inverse(self.q_wb[env_ids], up_w)
        error = torch.linalg.cross(accel_b / accel_norm.clamp_min(1e-6), up_b, dim=-1)
        error = torch.where(use_accel, error, torch.zeros_like(error))

        self.gyro_bias[env_ids] = self.gyro_bias[env_ids] - self.bias_ki * error * dt
        return gyro_b - self.gyro_bias[env_ids] + self.tilt_kp * error

    def integrate_gyro(
        self,
        gyro_b: torch.Tensor,
        dt: float,
        env_ids: torch.Tensor,
        accel_b: torch.Tensor | None = None,
        motion_acc_b: torch.Tensor | None = None,
    ):
        """Integrate angular velocity to update the IMU/body orientation estimate.

        If `accel_b` is given and the tilt correction is enabled, the rate is corrected
        toward the accelerometer's tilt first (see :meth:`_corrected_rate`), after removing
        the predicted motion acceleration `motion_acc_b` if given. All inputs are full-batch.
        """

        q = self.q_wb[env_ids]
        omega = gyro_b[env_ids]
        if accel_b is not None and (self.tilt_kp > 0.0 or self.bias_ki > 0.0):
            motion = None if motion_acc_b is None else motion_acc_b[env_ids]
            omega = self._corrected_rate(omega, accel_b[env_ids], dt, env_ids, motion)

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

    def projected_gravity(self) -> torch.Tensor:
        """Estimated gravity direction (unit vector) in the body frame, per env. Shape (N, 3).

        Roll and pitch only: yaw does not change it. (0, 0, -1) when upright.
        """

        gravity_dir_w = self.gravity_dir_w.unsqueeze(0).expand(self.num_envs, -1)
        return math_utils.quat_apply_inverse(self.q_wb, gravity_dir_w)

    def tilt_angle(self) -> torch.Tensor:
        """Angle (radians, per env) between the body's "up" axis and world-up, derived
        from this estimator's own on-line orientation estimate.

        Matches ``isaaclab.envs.mdp.terminations.bad_orientation``'s exact formula
        (``acos(-projected_gravity_b.z).abs()``), but sourced from ``q_wb`` here instead
        of simulator ground truth -- consistent with this class never using privileged
        state. Intended for callers (e.g. the standalone deployment scripts, which have
        no ``ManagerBasedRLEnv`` to auto-reset on a fall) to detect a fall themselves and
        call :meth:`reset` -- see ``TwipSensorSync`` below for the gym-based
        equivalent, which resets on every env reset.
        """

        gravity_dir_w = self.gravity_dir_w.unsqueeze(0).expand(self.num_envs, -1)
        projected_gravity_b = math_utils.quat_apply_inverse(self.q_wb, gravity_dir_w)
        return torch.acos((-projected_gravity_b[:, 2]).clamp(-1.0, 1.0)).abs()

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

        self.integrate_gyro(gyro_b, dt, all_ids, accel_b)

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
        tilt_kp: float = 0.0,
        bias_ki: float = 0.0,
        accel_gate: float = 2.0,
    ):
        super().__init__(num_envs, device, tilt_kp=tilt_kp, bias_ki=bias_ki, accel_gate=accel_gate)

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
# Sensor sync (physics-rate sampling, observation delay, estimator)
# =================================================================


@configclass
class TwipSensorSyncCfg:
    """Configuration of :class:`TwipSensorSync` (set on the env cfg as ``sensor_sync``)."""

    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["left_wheel_joint", "right_wheel_joint"])
    """The robot; `joint_names` select the drive wheels."""

    imu_cfg: SceneEntityCfg = SceneEntityCfg("imu")
    """The IMU sensor."""

    wheel_radius: float = 0.05
    """Wheel radius [m], converts wheel angular velocity into forward speed."""

    min_obs_delay_s: float = 0.0
    """Minimum sensor (observation) delay [s]. Rounded to whole physics steps."""

    max_obs_delay_s: float = 1.0 / 60.0
    """Maximum sensor (observation) delay [s]. Rounded to whole physics steps."""

    process_noise_velocity: float = 0.05
    process_noise_bias: float = 0.001
    measurement_noise: float = 0.05

    tilt_kp: float = 0.5
    """Accelerometer tilt-correction gain (deployed state_estimator default)."""

    bias_ki: float = 0.0
    """Gyro-bias learning gain (deployed state_estimator default)."""

    accel_gate: float = 2.0
    """Skip the tilt correction when |accel| is further than this from g [m/s^2]."""

    motion_comp: tuple[str, ...] = ()
    """Terms of the robot's own acceleration to remove from the accelerometer before the tilt
    correction (see :func:`imu_motion_acceleration`): any of "forward", "turn", "lever_arm".
    Empty = off (the deployed estimator's default until enabled there too)."""

    imu_offset: tuple[float, float, float] = (0.0, 0.0626, 0.087)
    """IMU position relative to the wheel axle (chassis_link origin), body frame [m] (twip.usd:
    body_link at z=0.067 on chassis_link, imu_link at (0, 0.0626, 0.02) on body_link)."""


class TwipSensorSync:
    """The deployed robot's sensing path, reproduced at physics rate.

    Mirrors TWIP-ROS2's `state_estimator` in ``gyro_integration: every_sample`` mode:

    * Every physics step, the raw sensors (IMU gyro + accel, wheel joint velocity)
      are sampled and passed through a per-episode random delay of whole physics steps,
      emulating transport/driver latency. The orientation estimate then integrates *every*
      delayed IMU sample (with accelerometer tilt correction), not one per control step.
    * Once per control step (observation time), the wheel + IMU Kalman filter runs on the latest
      delayed sample, like the state estimator's control tick.

    Physics-rate sampling also reads the IMU every physics step. With lazy sensor updates and a
    single read per control step, the PhysX IMU divides the velocity change over the whole
    control step by the physics dt, over-reporting dynamic acceleration by a factor of
    `decimation`.

    Per-physics-step samples come from :class:`~.actions.DelayedJointVelocityAction`,
    whose ``apply_actions`` runs once per physics substep (via
    :func:`sensor_sync_physics_step`). Each simulator state is processed exactly once, keyed
    by ``env._sim_step_counter``: ``apply_actions`` at counter ``c`` sees the state after physics
    step ``c - 1``, and the observation call sees the state after the last substep.
    """

    # raw sample layout: gyro(3) accel(3) wheel_vel(2)
    _GYRO = slice(0, 3)
    _ACCEL = slice(3, 6)
    _VEL = slice(6, 8)

    def __init__(self, cfg: TwipSensorSyncCfg, env: ManagerBasedEnv):
        # Imported here so this module stays loadable as a standalone file (TWIP-ROS2's
        # verify_kf_parity.py loads it without its package to check the estimator port).
        from .actions_cfg import seconds_to_steps

        self.cfg = cfg
        self.env = env
        self.num_envs = env.num_envs
        self.device = env.device

        self.asset_cfg = cfg.asset_cfg.copy()
        self.asset_cfg.resolve(env.scene)
        self.imu_cfg = cfg.imu_cfg.copy()

        self.kf = WheelImuVelocityKalmanFilter(
            num_envs=self.num_envs,
            device=self.device,
            process_noise_velocity=cfg.process_noise_velocity,
            process_noise_bias=cfg.process_noise_bias,
            measurement_noise=cfg.measurement_noise,
            tilt_kp=cfg.tilt_kp,
            bias_ki=cfg.bias_ki,
            accel_gate=cfg.accel_gate,
        )

        self._min_delay = seconds_to_steps(cfg.min_obs_delay_s, env.physics_dt)
        self._max_delay = seconds_to_steps(cfg.max_obs_delay_s, env.physics_dt)
        if not 0 <= self._min_delay <= self._max_delay:
            raise ValueError(f"Invalid observation delay range [{cfg.min_obs_delay_s}, {cfg.max_obs_delay_s}] s.")
        self._delay_buffer = DelayBuffer(self._max_delay, self.num_envs, device=self.device)
        self._sample_delays(torch.arange(self.num_envs, device=self.device))

        # latest delayed sample, and the Kalman filter's [v_y, v_z] at the last control step
        self.sample = torch.zeros(self.num_envs, 8, device=self.device)
        self.lin_vel = torch.zeros(self.num_envs, 2, device=self.device)

        # motion compensation: previous sample's gyro and wheel speed, for finite-difference rates
        unknown = set(cfg.motion_comp) - {"forward", "turn", "lever_arm"}
        if unknown:
            raise ValueError(f"Unknown motion_comp terms: {sorted(unknown)}")
        self._imu_offset = torch.tensor(cfg.imu_offset, device=self.device)
        self._prev_gyro = torch.zeros(self.num_envs, 3, device=self.device)
        self._prev_v_fwd = torch.zeros(self.num_envs, device=self.device)

        # bookkeeping: last simulator state sampled, last control step synced, envs reset since
        self._sampled_key = -1
        self._synced_key = -1
        self._pending_reset = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)

    @property
    def gyro(self) -> torch.Tensor:
        """Latest delayed IMU angular velocity (body frame) [rad/s]. Shape (num_envs, 3)."""
        return self.sample[:, self._GYRO]

    @property
    def accel(self) -> torch.Tensor:
        """Latest delayed IMU proper acceleration (body frame) [m/s^2]. Shape (num_envs, 3)."""
        return self.sample[:, self._ACCEL]

    @property
    def wheel_vel(self) -> torch.Tensor:
        """Latest delayed wheel joint velocities [rad/s]. Shape (num_envs, 2)."""
        return self.sample[:, self._VEL]

    @property
    def delay_steps(self) -> torch.Tensor:
        """Current per-env sensor delay [physics steps]."""
        return self._delay_buffer.time_lags

    def _sample_delays(self, env_ids: torch.Tensor):
        delays = torch.randint(self._min_delay, self._max_delay + 1, (len(env_ids),), device=self.device, dtype=torch.int)
        self._delay_buffer.set_time_lag(delays, env_ids)

    def _read_sensors(self) -> torch.Tensor:
        robot: Articulation = self.env.scene[self.asset_cfg.name]
        imu: Imu = self.env.scene[self.imu_cfg.name]
        joint_ids = self.asset_cfg.joint_ids
        return torch.cat(
            [
                imu.data.ang_vel_b.torch,
                imu.data.lin_acc_b.torch,
                robot.data.joint_vel.torch[:, joint_ids],
            ],
            dim=-1,
        )

    def _advance(self, delayed: torch.Tensor, env_ids: torch.Tensor):
        """Advance the orientation estimate of `env_ids` by one delayed physics-rate sample.

        Like the deployed `_integrate_sample`: an uninitialized estimate is initialized from the
        accelerometer and that sample is not integrated.
        """

        self.sample[env_ids] = delayed[env_ids]

        uninitialized = ~self.kf.orientation_initialized[env_ids]
        init_ids = env_ids[uninitialized]
        step_ids = env_ids[~uninitialized]
        gyro = self.sample[:, self._GYRO]
        accel = self.sample[:, self._ACCEL]
        dt = self.env.physics_dt

        motion_acc = None
        if self.cfg.motion_comp:
            v_fwd = wheel_forward_speed(self.sample[:, self._VEL].mean(dim=-1), gyro[:, 0], self.cfg.wheel_radius)
            # Rates by finite difference over this sample; zero on the first sample after a reset.
            gyro_dot = (gyro - self._prev_gyro) / dt
            v_fwd_dot = (v_fwd - self._prev_v_fwd) / dt
            terms = self.cfg.motion_comp
            motion_acc = imu_motion_acceleration(
                self.kf.q_wb, gyro, gyro_dot, v_fwd, v_fwd_dot, self._imu_offset,
                forward="forward" in terms, turn="turn" in terms, lever_arm="lever_arm" in terms,
            )
            self._prev_gyro[env_ids] = gyro[env_ids]
            self._prev_v_fwd[env_ids] = v_fwd[env_ids]

        if init_ids.numel() > 0:
            self.kf.initialize_orientation_from_accel(accel, init_ids)
        if step_ids.numel() > 0:
            self.kf.integrate_gyro(gyro, dt, step_ids, accel, motion_acc)

    def mark_reset(self, env_ids: Sequence[int] | torch.Tensor | None):
        """Flag environments as reset; handled at the next :meth:`sync`."""

        self._pending_reset[slice(None) if env_ids is None else env_ids] = True

    def physics_step(self, key: int):
        """Process the simulator state after physics step `key`, once."""

        if key <= self._sampled_key:
            return
        self._sampled_key = key
        delayed = self._delay_buffer.compute(self._read_sensors())
        self._advance(delayed, torch.arange(self.num_envs, device=self.device))

    def sync(self):
        """Bring the sensor sync up to the current control step (idempotent within a step)."""

        env = self.env
        key = env._sim_step_counter

        new_episode = self._pending_reset.clone()
        reset_ids = new_episode.nonzero(as_tuple=False).squeeze(-1)

        if key == self._synced_key and reset_ids.numel() == 0:
            return

        if reset_ids.numel() > 0:
            self._pending_reset[reset_ids] = False
            self._delay_buffer.reset(reset_ids)
            self._sample_delays(reset_ids)
            self.kf.reset(reset_ids)

        if key > self._sampled_key:
            self.physics_step(key)
        elif reset_ids.numel() > 0:
            # This state was already sampled before the reset (env.reset() without a step in
            # between, or observations computed both before and after resets within one step).
            # Re-sample just the reset envs; their delay buffers are empty, so their delayed
            # sample is the current one.
            self._advance(self._read_sensors(), reset_ids)

        # Control tick: Kalman filter on the latest delayed sample. Run once per control step per
        # env; a re-sync after a mid-step reset only updates the reset envs.
        update = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        if key == self._synced_key:
            update = new_episode
        self._synced_key = key

        x_prev, P_prev = self.kf.x.clone(), self.kf.P.clone()
        linear_acc_b = self.kf.compensate_gravity(self.sample[:, self._ACCEL])
        # Both wheel joints' physics:axis resolve to the same +X (lateral) direction in the
        # chassis frame (see twip.usd, left/right_wheel_joint localRot0). For a wheel rolling
        # without slip, v_center = omega * radius * (axis x up); with axis=+X and up=+Z, that
        # direction is -Y, so a positive joint velocity rolls the robot *backward*. Negate to
        # get a +Y-forward-positive measurement, matching root_lin_vel_b's convention.
        wheel_velocity = -self.sample[:, self._VEL].mean(dim=-1) * self.cfg.wheel_radius
        self.kf.kalman_update(linear_acc_b[:, 1:3], wheel_velocity, env.step_dt)
        if not torch.all(update):
            self.kf.x = torch.where(update[:, None], self.kf.x, x_prev)
            self.kf.P = torch.where(update[:, None, None], self.kf.P, P_prev)
        self.lin_vel = self.kf.x[:, 0:2].clone()


_SENSOR_SYNC_ATTR = "_twip_sensor_sync"


def get_sensor_sync(env: ManagerBasedEnv) -> TwipSensorSync:
    """Lazily create (and cache on `env`) the sensor sync from ``env.cfg.sensor_sync``."""

    sensor_sync: TwipSensorSync | None = getattr(env, _SENSOR_SYNC_ATTR, None)
    if sensor_sync is None:
        sensor_sync = TwipSensorSync(env.cfg.sensor_sync, env)
        setattr(env, _SENSOR_SYNC_ATTR, sensor_sync)
    return sensor_sync


def sensor_sync_physics_step(env: ManagerBasedEnv):
    """Per-physics-substep hook (called from the action term's ``apply_actions``, before the
    simulator step): processes the state after the previous physics step. No-op until an
    observation has created the sensor sync."""

    sensor_sync: TwipSensorSync | None = getattr(env, _SENSOR_SYNC_ATTR, None)
    if sensor_sync is not None:
        sensor_sync.physics_step(env._sim_step_counter - 1)



def sensor_sync_reset(env: ManagerBasedEnv, env_ids: Sequence[int] | None):
    """Reset hook (called from the action term's ``reset``, i.e. on every env reset)."""

    sensor_sync: TwipSensorSync | None = getattr(env, _SENSOR_SYNC_ATTR, None)
    if sensor_sync is not None:
        sensor_sync.mark_reset(env_ids)


def get_kalman_filter(env: ManagerBasedEnv, cache_key: str = "robot_imu") -> WheelImuVelocityKalmanFilter | None:
    """Read-only lookup of the sensor sync's Kalman filter, for any ROS bridge that needs the
    same orientation/velocity estimate (e.g. `Twip.utils.ros_odom.OdomPublisher`) without
    triggering its creation. Returns None before the first observation (e.g. before the first
    `env.reset()`). `cache_key` is kept for backward compatibility and ignored.
    """
    sensor_sync: TwipSensorSync | None = getattr(env, _SENSOR_SYNC_ATTR, None)
    return None if sensor_sync is None else sensor_sync.kf


# =================================================================
# Observation-manager entry points
# =================================================================


def synced_imu_ang_vel(env: ManagerBasedEnv) -> torch.Tensor:
    """Delayed IMU angular velocity (body frame) [rad/s]. Shape (num_envs, 3)."""
    sensor_sync = get_sensor_sync(env)
    sensor_sync.sync()
    return sensor_sync.gyro.clone()


def synced_imu_lin_acc(env: ManagerBasedEnv) -> torch.Tensor:
    """Delayed IMU proper acceleration (body frame) [m/s^2]. Shape (num_envs, 3)."""
    sensor_sync = get_sensor_sync(env)
    sensor_sync.sync()
    return sensor_sync.accel.clone()


def synced_lin_vel_y(env: ManagerBasedEnv) -> torch.Tensor:
    """Kalman-filtered forward body velocity v_y [m/s], from wheel odometry + IMU. Shape (num_envs, 1).

    The filter's vertical velocity v_z is not observed: it has no measurement, is integrated
    open-loop and drifts (it does not feed back into v_y).
    """
    sensor_sync = get_sensor_sync(env)
    sensor_sync.sync()
    return sensor_sync.lin_vel[:, 0:1].clone()


def synced_projected_gravity(env: ManagerBasedEnv) -> torch.Tensor:
    """Estimated gravity direction in the body frame (unit vector, (0, 0, -1) upright), from the
    state estimator's orientation, i.e. what the robot itself believes. Shape (num_envs, 3)."""
    sensor_sync = get_sensor_sync(env)
    sensor_sync.sync()
    return sensor_sync.kf.projected_gravity()


def synced_joint_vel(env: ManagerBasedEnv) -> torch.Tensor:
    """Delayed wheel joint velocities [rad/s]. Shape (num_envs, 2)."""
    sensor_sync = get_sensor_sync(env)
    sensor_sync.sync()
    return sensor_sync.wheel_vel.clone()
