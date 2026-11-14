# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.sensors import Pva

    from .commands import TwipVelocityCommandCfg


class TwipVelocityCommand(UniformVelocityCommand):
    """:class:`UniformVelocityCommand` for the TWIP: base_link frame, heading hold, yaw-rate arrow.

    * Frame: the command is [v_x (forward), v_y (unused, 0), yaw rate] in base_link (X forward,
      Y left, Z up). The tracking metrics and the velocity arrows use the ``base_sensor_name`` PVA
      (the wheel axle in base_link axes) rather than the articulation root's data.
    * Heading hold (``cfg.heading_hold``): the sampled yaw rate is omega_ref; each step the target
      heading advances by omega_ref * dt and the commanded yaw rate is
      ``clip(omega_ref + k * wrap(target - heading), +-heading_max_rate)``, with the target kept
      within ``max_heading_error`` of the heading. The target starts at the robot's heading each
      episode.
    * A purple straight arrow shows the yaw-rate command: along the robot's local -Y (right) for a
      positive (counter-clockwise) command, +Y for a negative one, scaled with ``|yaw rate|``.
    """

    cfg: TwipVelocityCommandCfg

    def __init__(self, cfg: TwipVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.base: Pva = env.scene[cfg.base_sensor_name]
        self._q_root_base = torch.tensor(cfg.base_root_rot, device=self.device).expand(self.num_envs, 4)
        self.ang_vel_ref = torch.zeros(self.num_envs, device=self.device)
        self.hold_target = torch.zeros(self.num_envs, device=self.device)
        self._hold_init = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def heading(self) -> torch.Tensor:
        """Heading of base_link's +X about world Z [rad].

        From the articulation root's orientation and the fixed root -> base_link rotation
        (``cfg.base_root_rot``), rather than a sensor's data, which is stale until the first
        physics step after a reset."""
        q_base = math_utils.quat_mul(self.robot.data.root_quat_w.torch, self._q_root_base)
        forward = math_utils.quat_apply(q_base, torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(self.num_envs, 3))
        return torch.atan2(forward[:, 1], forward[:, 0])

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        extras = super().reset(env_ids)
        # The target is set from the robot's heading at the next update (after the reset state is
        # simulated and the sensor has it).
        self._hold_init[slice(None) if env_ids is None else env_ids] = False
        return extras

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        self.ang_vel_ref[env_ids] = self.vel_command_b[env_ids, 2]

    def _update_command(self):
        super()._update_command()  # zeroes the standing envs' command
        if not self.cfg.heading_hold:
            return
        omega_ref = torch.where(self.is_standing_env, torch.zeros_like(self.ang_vel_ref), self.ang_vel_ref)
        psi = self.heading()
        self.hold_target = torch.where(self._hold_init, self.hold_target, psi)
        self._hold_init[:] = True
        err = math_utils.wrap_to_pi(self.hold_target + omega_ref * self._env.step_dt - psi)
        err = err.clamp(-self.cfg.max_heading_error, self.cfg.max_heading_error)
        self.hold_target = math_utils.wrap_to_pi(psi + err)
        self.vel_command_b[:, 2] = (omega_ref + self.cfg.heading_stiffness * err).clamp(
            -self.cfg.heading_max_rate, self.cfg.heading_max_rate
        )

    def _update_metrics(self):
        # as the parent, with ground-truth velocity in base_link axes
        lin_vel, ang_vel = self.base.data.lin_vel_b.torch, self.base.data.ang_vel_b.torch
        self._error_xy_sum += torch.linalg.norm(self.vel_command_b[:, :2] - lin_vel[:, :2], dim=-1)
        self._error_yaw_sum += torch.abs(self.vel_command_b[:, 2] - ang_vel[:, 2])
        self._step_count += 1.0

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
        if not self.robot.is_initialized:
            return
        base_pos_w = self.robot.data.root_pos_w.torch.clone()
        base_pos_w[:, 2] += 0.5
        # linear velocity arrows (command and ground truth), in base_link axes
        vel_des_scale, vel_des_quat = self._resolve_xy_velocity_to_arrow(self.command[:, :2])
        vel_scale, vel_quat = self._resolve_xy_velocity_to_arrow(self.base.data.lin_vel_b.torch[:, :2])
        self.goal_vel_visualizer.visualize(base_pos_w, vel_des_quat, vel_des_scale)
        self.current_vel_visualizer.visualize(base_pos_w, vel_quat, vel_scale)
        # yaw-rate arrow, stacked above
        base_pos_w[:, 2] += 0.2
        arrow_scale, arrow_quat = self._resolve_yaw_to_arrow(self.command[:, 2])
        self.yaw_vel_visualizer.visualize(base_pos_w, arrow_quat, arrow_scale)

    def _resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """As the parent, but rotating from base_link (not the articulation root) to the world."""
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(xy_velocity.shape[0], 1)
        arrow_scale[:, 0] *= torch.linalg.norm(xy_velocity, dim=1) * 3.0
        heading_angle = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        return arrow_scale, math_utils.quat_mul(self.base.data.quat_w.torch, arrow_quat)

    def _resolve_yaw_to_arrow(self, yaw_rate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Straight-arrow encoding of a signed yaw rate along the robot's local Y axis."""
        default_scale = self.yaw_vel_visualizer.cfg.markers["arrow"].scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(self.num_envs, 1)
        arrow_scale[:, 0] *= torch.abs(yaw_rate) * 3.0

        # -pi/2 (local -Y, right) for a positive (counter-clockwise) rate, +pi/2 (local +Y) for a
        # negative one.
        heading_angle = torch.where(yaw_rate >= 0.0, -0.5 * torch.pi, 0.5 * torch.pi)
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        return arrow_scale, math_utils.quat_mul(self.base.data.quat_w.torch, arrow_quat)
