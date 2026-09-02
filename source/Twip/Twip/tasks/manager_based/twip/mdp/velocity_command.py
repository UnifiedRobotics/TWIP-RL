# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from .commands import TwipVelocityCommandCfg


class TwipVelocityCommand(UniformVelocityCommand):
    """:class:`UniformVelocityCommand` plus a purple straight-arrow marker for the yaw-rate command.

    The arrow points along the robot's local -X axis for a positive (counter-clockwise,
    about +Z) command and along local +X for a negative (clockwise) command; its length
    scales with ``|ang_vel_z|``. Local X is otherwise unused by the parent's linear-velocity
    arrows in this task -- forward is local Y here (see ``track_lin_vel_y_exp`` /
    ``ranges.lin_vel_y``) -- so the yaw arrow reads as a distinct, perpendicular indicator
    rather than overlapping the linear one.
    """

    cfg: TwipVelocityCommandCfg

    def _set_debug_vis_impl(self, debug_vis: bool):
        # let the parent create/manage its own linear-velocity markers
        super()._set_debug_vis_impl(debug_vis)

        if debug_vis:
            if not hasattr(self, "yaw_vel_visualizer"):
                self.yaw_vel_visualizer = VisualizationMarkers(self.cfg.yaw_vel_visualizer_cfg)
            self.yaw_vel_visualizer.set_visibility(True)
        else:
            if hasattr(self, "yaw_vel_visualizer"):
                self.yaw_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # keep the parent's linear-velocity arrows updating
        super()._debug_vis_callback(event)

        if not self.robot.is_initialized:
            return

        base_pos_w = self.robot.data.root_pos_w.torch.clone()
        base_pos_w[:, 2] += 0.7  # stack above the linear-velocity arrows

        arrow_scale, arrow_quat = self._resolve_yaw_to_arrow(self.command[:, 2])
        self.yaw_vel_visualizer.visualize(base_pos_w, arrow_quat, arrow_scale)

    def _resolve_yaw_to_arrow(self, yaw_rate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Straight-arrow encoding of a signed yaw rate along the robot's local X axis."""
        default_scale = self.yaw_vel_visualizer.cfg.markers["arrow"].scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(self.num_envs, 1)
        arrow_scale[:, 0] *= torch.abs(yaw_rate) * 3.0

        # atan2(0, -yaw_rate) -> 0 (+local X) for a negative (clockwise) rate, pi (-local X) for a
        # positive (counter-clockwise) one.
        heading_angle = torch.atan2(torch.zeros_like(yaw_rate), -yaw_rate)
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        base_quat_w = self.robot.data.root_quat_w.torch
        arrow_quat = math_utils.quat_mul(base_quat_w, arrow_quat)

        return arrow_scale, arrow_quat
