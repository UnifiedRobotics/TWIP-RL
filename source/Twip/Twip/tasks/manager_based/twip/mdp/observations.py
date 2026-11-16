"""Observation terms: the TWIP's forward velocity estimated from the sensors the real robot has
(wheel encoders + TM151 IMU), fused by a Kalman filter.

Body frame = base_link (ROS REP 103): X forward, Y left (wheel axle), Z up. The IMU (gyro +
accelerometer) and the PVA (orientation -> projected gravity) both sit on ``imu_link``, which has
base_link's axes.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import ObservationTermCfg
    from isaaclab.sensors import Imu, Pva

GRAVITY = 9.81


# =================================================================
# Velocity Kalman filter (ported 1:1 to TWIP-ROS2's state estimator)
# =================================================================


class WheelImuVelocityKalmanFilter:
    """Batched Kalman filter estimating the TWIP's body-frame velocity from wheel + IMU sensors.

    Sensor fusion:
        - Wheel encoders give the mean wheel-surface speed, a noisy but drift-free measurement of
          forward velocity. There is no direct sensor for vertical velocity.
        - The gravity-compensated IMU acceleration is integrated to predict both forward and
          vertical velocity. This is accurate short-term but drifts, so an accelerometer bias is
          estimated for each axis.

    State (per environment):
        x = [v_fwd, v_z, b_fwd, b_z]
            v_fwd : forward velocity (corrected by the wheel measurement)
            v_z   : vertical velocity (open-loop; propagated by the IMU only)
            b_fwd : forward-axis accelerometer bias
            b_z   : vertical-axis accelerometer bias

    The wheel encoder only measures v_fwd, i.e. the measurement model is the fixed row vector
    H = [1, 0, 0, 0]; the correct step below is hand-specialized to that.

    TWIP-ROS2's ``twip_state_estimator/estimation.py`` is a numpy port of this class, checked
    against it by its ``test/verify_kf_parity.py`` (which loads this file standalone).
    """

    NUM_STATES = 4

    def __init__(
        self,
        num_envs: int,
        device: str,
        process_noise_velocity: float = 0.05,
        process_noise_bias: float = 0.001,
        measurement_noise: float = 0.05,
        initial_velocity_variance: float = 1.0,
        initial_bias_variance: float = 1.0,
    ):
        self.num_envs = num_envs
        self.device = device
        self.measurement_noise = measurement_noise

        self.x = torch.zeros(num_envs, self.NUM_STATES, device=device, dtype=torch.float32)

        self._P_init = torch.diag(
            torch.tensor(
                [initial_velocity_variance, initial_velocity_variance, initial_bias_variance, initial_bias_variance],
                device=device,
                dtype=torch.float32,
            )
        )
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
        self.x[env_ids] = 0.0
        self.P[env_ids] = self._P_init

    def kalman_update(
        self,
        acceleration_fwd_z: torch.Tensor,
        wheel_velocity: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """Run one predict + correct step.

        Args:
            acceleration_fwd_z: Gravity-compensated body-frame [a_fwd, a_z]. Shape (N, 2).
            wheel_velocity: Mean wheel-surface forward speed. Shape (N,).
            dt: Time since the last update [s].

        Returns:
            Updated [v_fwd, v_z] estimate. Shape (N, 2).
        """

        # Predict: propagate velocity via bias-corrected acceleration.
        accel_bias = self.x[:, 2:4]
        self.x[:, 0:2] = self.x[:, 0:2] + (acceleration_fwd_z - accel_bias) * dt

        F = self._I.clone()
        F[0, 2] = -dt
        F[1, 3] = -dt

        # F, Q are shared across the batch; matmul broadcasts them against self.P (N, 4, 4).
        self.P = F @ self.P @ F.T + self.Q

        # Correct: the wheel encoder measures v_fwd = x[0] only, i.e. H = [1, 0, 0, 0].
        S = self.P[:, 0, 0] + self.measurement_noise
        K = self.P[:, :, 0] / S.unsqueeze(-1)  # Kalman gain, shape (N, 4)

        innovation = wheel_velocity - self.x[:, 0]
        self.x = self.x + K * innovation.unsqueeze(-1)

        # Joseph-form covariance update, specialized to H = [1, 0, 0, 0].
        KH = torch.zeros_like(self.P)
        KH[:, :, 0] = K
        IKH = self._I - KH

        self.P = IKH @ self.P @ IKH.transpose(1, 2) + self.measurement_noise * (K.unsqueeze(-1) @ K.unsqueeze(-2))

        return self.x[:, 0:2]


# =================================================================
# Observation term: Kalman-filtered forward velocity
# =================================================================


_LIN_VEL_ESTIMATOR_ATTR = "_twip_lin_vel_estimator"
_WHEELS_CFG = SceneEntityCfg("robot", joint_names=["left_wheel_joint", "right_wheel_joint"])


class wheel_imu_lin_vel_x(ManagerTermBase):
    """Forward ground speed v_x [m/s] from wheel odometry + IMU. Shape (num_envs, 1).

    Runs :class:`WheelImuVelocityKalmanFilter` at the sensor rate: after every physics step
    (hooked onto ``env.scene.update``), it predicts with that step's IMU sample and corrects with
    that step's wheel reading. The observation returns the latest estimate. Sampling only once per
    control step would alias the physics-rate contact chatter in the accelerometer.

    Velocities of different points on a pitching TWIP differ by the lever arm ``w x r``
    (``w_y * h``: 0.5 m/s at 3 rad/s and h = 0.177 m), so the wheel model and the accelerometer are
    brought to one point, the IMU, and one frame, the level frame (forward = body +X projected on
    the ground plane, up = -g). Only the gyro and the projected gravity are needed for this, and no
    angular acceleration.

    * Accelerometer (filter input): ``a = f + 9.81 * g_b``, with ``f`` the IMU's specific force
      (+9.81 on Z at rest) and ``g_b`` the PVA's projected gravity ((0, 0, -1) upright), so ``a``
      is 0 at rest; then [a . forward, a . up].
    * Wheel model (filter measurement): ``v_axle = r * (mean(qd_left, qd_right) + w_y)``. Both
      wheel joints turn about base_link +Y (their local Z, rotated by the URDF joint origins), so a
      positive joint velocity rolls forward. The joint velocity is relative to the body: adding the
      body pitch rate w_y (gyro) gives the wheel's spin relative to the ground, so pitching in place
      reads as zero speed. This is the axle's ground speed; the IMU's is
      ``v_axle + (w x (0, 0, imu_height)) . forward``.
    * Output: the filtered IMU speed moved to ``output_height`` above the axle the same way
      (0: the axle, i.e. the robot's ground speed).

    The filter's vertical velocity is not observed: it has no measurement and drifts.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        # the filter runs from the scene-update hook, so the parameters are read here (defaults from __call__)
        defaults = inspect.signature(type(self).__call__).parameters
        params = {k: p.default for k, p in defaults.items() if p.default is not inspect.Parameter.empty}
        params.update(cfg.params)
        self._params = params

        self.kf = WheelImuVelocityKalmanFilter(
            num_envs=env.num_envs,
            device=env.device,
            process_noise_velocity=params["process_noise_velocity"],
            process_noise_bias=params["process_noise_bias"],
            measurement_noise=params["measurement_noise"],
            initial_velocity_variance=params["initial_velocity_variance"],
            initial_bias_variance=params["initial_bias_variance"],
        )
        # resolve the wheel joint ids here: defaults not passed in cfg.params aren't resolved by the manager
        asset_cfg: SceneEntityCfg = params["asset_cfg"].copy()
        # When asset_cfg comes from cfg.params the manager has already resolved it; Isaac Lab 3.0
        # rejects re-resolving a cfg whose joint_ids are set, so re-derive them from the names.
        asset_cfg.joint_ids = slice(None)
        asset_cfg.resolve(env.scene)
        self._wheel_ids = asset_cfg.joint_ids
        self._robot: Articulation = env.scene[asset_cfg.name]
        self._imu: Imu = env.scene[params["imu_cfg"].name]
        self._pva: Pva = env.scene[params["pva_cfg"].name]
        self.lin_vel = torch.zeros(env.num_envs, 1, device=env.device)

        scene_update = env.scene.update

        def update_and_filter(dt: float):
            scene_update(dt=dt)
            self._physics_step(dt)

        env.scene.update = update_and_filter
        setattr(env, _LIN_VEL_ESTIMATOR_ATTR, self)

    def reset(self, env_ids: torch.Tensor | None = None):
        self.kf.reset(env_ids)
        self.lin_vel[slice(None) if env_ids is None else env_ids] = 0.0

    def _physics_step(self, dt: float):
        """One filter step on the sensor readings after a physics step of `dt` seconds."""
        if dt <= 0.0:
            return
        imu_height = self._params["imu_height"]

        gyro = self._imu.data.ang_vel_b.torch
        gravity = self._pva.data.projected_gravity_b.torch
        accel_comp = self._imu.data.lin_acc_b.torch + GRAVITY * gravity

        # level frame in body coordinates: up = -g, forward = body +X with its vertical part removed
        up = -gravity
        forward = torch.zeros_like(gravity)
        forward[:, 0] = 1.0
        forward = forward - up[:, 0:1] * up
        forward = forward / forward.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        accel_level = torch.stack([(accel_comp * forward).sum(-1), (accel_comp * up).sum(-1)], dim=-1)

        # forward speed of a point h above the axle relative to the axle: (w x (0, 0, h)) . forward
        lever = torch.stack([gyro[:, 1], -gyro[:, 0]], dim=-1)  # w x (0, 0, 1), X and Y
        lever_fwd = (lever * forward[:, 0:2]).sum(-1)

        wheel_vel = self._robot.data.joint_vel.torch[:, self._wheel_ids].mean(dim=-1)
        axle_velocity = (wheel_vel + gyro[:, 1]) * self._params["wheel_radius"]
        imu_velocity = axle_velocity + lever_fwd * imu_height

        self.kf.kalman_update(accel_level, imu_velocity, dt)
        self.lin_vel = (self.kf.x[:, 0] - lever_fwd * (imu_height - self._params["output_height"])).unsqueeze(-1)

    def __call__(
        self,
        env: ManagerBasedEnv,
        asset_cfg: SceneEntityCfg = _WHEELS_CFG,
        imu_cfg: SceneEntityCfg = SceneEntityCfg("imu"),
        pva_cfg: SceneEntityCfg = SceneEntityCfg("pva"),
        wheel_radius: float = 0.05,
        imu_height: float = 0.1772,
        output_height: float = 0.0,
        process_noise_velocity: float = 1.0e-6,
        process_noise_bias: float = 1.0e-6,
        measurement_noise: float = 0.02,
        initial_velocity_variance: float = 1.0e-3,
        initial_bias_variance: float = 1.0e-4,
    ) -> torch.Tensor:
        """``imu_height``: imu_link above the wheel axle along body Z [m] (0.05 axle -> body_link
        + 0.1272 body_link -> imu_link, URDF v2). ``output_height``: point whose speed is returned,
        above the axle [m].

        Filter tuning (variances, per physics step of 0.01 s):
            process_noise_velocity    (0.1 m/s^2 accelerometer noise * 0.01 s)^2
            process_noise_bias        slow accelerometer-bias random walk
            measurement_noise         wheel model error ~0.14 m/s (wheel slip dominates)
            initial_velocity_variance the robot spawns at rest
            initial_bias_variance     accelerometer bias ~0.01 m/s^2
        """
        return self.lin_vel.clone()


def find_lin_vel_estimator(env: ManagerBasedEnv) -> wheel_imu_lin_vel_x | None:
    """Read-only lookup of the env's :class:`wheel_imu_lin_vel_x` term (None if the env has none),
    for scripts and ROS bridges that need the robot's own velocity estimate."""
    return getattr(env, _LIN_VEL_ESTIMATOR_ATTR, None)
