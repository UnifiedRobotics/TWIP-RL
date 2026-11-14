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
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


# Ground truth for the rewards comes from the "base" PVA sensor
_BASE = SceneEntityCfg("base")


def _base_lin_vel(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    return env.scene[sensor_cfg.name].data.lin_vel_b.torch

def track_lin_vel_x_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, sensor_cfg: SceneEntityCfg = _BASE
) -> torch.Tensor:
    """Reward tracking of the commanded forward velocity (base_link x) using an exponential kernel."""
    lin_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 0] - _base_lin_vel(env, sensor_cfg)[:, 0])
    return torch.exp(-lin_vel_error / std**2)