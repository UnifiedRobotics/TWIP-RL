# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    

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