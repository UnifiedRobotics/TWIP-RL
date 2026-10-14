from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointVelocityAction
from isaaclab.utils.buffers import DelayBuffer

from .actions_cfg import seconds_to_steps
from .observations import sensor_sync_physics_step, sensor_sync_reset

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .actions_cfg import DelayedJointVelocityActionCfg


class DelayedJointVelocityAction(JointVelocityAction):
    """Joint velocity action applied with a per-episode random delay of whole physics steps.

    Emulates the deployed loop's latency (IMU -> estimator -> policy -> CAN -> motor): each
    environment samples a delay in [`min_delay_s`, `max_delay_s`] at reset, and every physics
    substep applies the processed action from that many physics steps ago.

    `apply_actions` is the only hook Isaac Lab calls once per physics substep (inside the
    decimation loop, with sensors already updated for the previous substep), so it also advances
    the sensor sync (`mdp.observations.TwipSensorSync`) at physics rate. `reset` is
    called on every env reset, so it also flags the reset envs to the sensor sync.
    """

    cfg: DelayedJointVelocityActionCfg

    def __init__(self, cfg: DelayedJointVelocityActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        physics_dt = env.physics_dt
        self._min_delay = seconds_to_steps(cfg.min_delay_s, physics_dt)
        self._max_delay = seconds_to_steps(cfg.max_delay_s, physics_dt)
        if not 0 <= self._min_delay <= self._max_delay:
            raise ValueError(f"Invalid action delay range [{cfg.min_delay_s}, {cfg.max_delay_s}] s.")

        self._delay_buffer = DelayBuffer(self._max_delay, self.num_envs, device=self.device)
        self._sample_delays(None)

    @property
    def delay_steps(self) -> torch.Tensor:
        """Current per-env action delay [physics steps]."""
        return self._delay_buffer.time_lags

    def _sample_delays(self, env_ids: Sequence[int] | None):
        num = self.num_envs if env_ids is None else len(env_ids)
        delays = torch.randint(self._min_delay, self._max_delay + 1, (num,), device=self.device, dtype=torch.int)
        self._delay_buffer.set_time_lag(delays, env_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        self._delay_buffer.reset(env_ids)
        self._sample_delays(env_ids)
        sensor_sync_reset(self._env, env_ids)

    def apply_actions(self):
        sensor_sync_physics_step(self._env)

        delayed_actions = self._delay_buffer.compute(self.processed_actions)
        self._asset.set_joint_velocity_target_index(target=delayed_actions, joint_ids=self._joint_ids)
