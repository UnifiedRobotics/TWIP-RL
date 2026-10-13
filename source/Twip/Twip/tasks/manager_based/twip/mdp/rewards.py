# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


def track_lin_vel_y_quad(
        env, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:

    asset = env.scene[asset_cfg.name]

    goal_velocity = env.command_manager.get_command(command_name)[:, 1]
    current_velocity = asset.data.root_lin_vel_b[:, 1]
    velocity_error = goal_velocity - current_velocity
    reward = 1.0 - std * torch.square(velocity_error)

    return torch.clamp(reward, min=-1.0)


def track_ang_vel_z_quad(
        env, std: float,command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward tracking of commanded angular velocity around the Z axis using a quadratic function."""

    asset = env.scene[asset_cfg.name]

    goal_ang_velocity = env.command_manager.get_command(command_name)[:, 2]
    current_ang_velocity = asset.data.root_ang_vel_b[:, 2]
    ang_velocity_error = goal_ang_velocity - current_ang_velocity
    reward = 1.0 - std * torch.square(ang_velocity_error)

    return torch.clamp(reward, min=-1.0)


def track_lin_vel_y_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (y axis) using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # compute the error
    lin_vel_error = torch.square(
        env.command_manager.get_command(command_name)[:, 1] - asset.data.root_lin_vel_b[:, 1]
    )
    return torch.exp(-lin_vel_error / std**2)


class _SustainedVelocityBase(ManagerTermBase):
    """Base for rewards that pay for *holding* a commanded velocity for a sustained period.

    A per-env timer counts consecutive steps in which the tracked velocity is within ``tol`` of the
    command. The reward is the timer as a fraction of ``hold_time_s`` (clamped to 1), so it ramps
    up while the target is held and drops back to 0 as soon as the error exceeds ``tol`` (pushes,
    command changes, or simply drifting off). This pays for *staying* at the target rather than
    merely crossing it. A zero command is treated like any other: holding v~0 pays.

    Subclasses implement :meth:`_velocity_error`.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.hold_steps = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            self.hold_steps.zero_()
        else:
            self.hold_steps[env_ids] = 0.0
        return {}

    def _velocity_error(self, env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        raise NotImplementedError

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        tol: float,
        hold_time_s: float = 1.0,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        on_target = self._velocity_error(env, command_name, asset_cfg) < tol
        self.hold_steps = torch.where(on_target, self.hold_steps + 1.0, torch.zeros_like(self.hold_steps))

        return torch.clamp(self.hold_steps * env.step_dt / hold_time_s, max=1.0)


class sustained_lin_vel_y(_SustainedVelocityBase):
    """Reward holding the commanded y-axis linear velocity (m/s) within ``tol`` for ``hold_time_s``."""

    def _velocity_error(self, env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        return torch.abs(env.command_manager.get_command(command_name)[:, 1] - asset.data.root_lin_vel_b.torch[:, 1])


class sustained_ang_vel_z(_SustainedVelocityBase):
    """Reward holding the commanded z-axis angular velocity (rad/s) within ``tol`` for ``hold_time_s``."""

    def _velocity_error(self, env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        return torch.abs(env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_b.torch[:, 2])
