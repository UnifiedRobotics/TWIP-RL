# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for :class:`TwipVelocityCommand`.

Split from the command-term implementation (``velocity_command.py``), same as upstream
Isaac Lab splits ``commands_cfg.py`` from ``velocity_command.py``: this file must stay
importable (and cheap to import) at env-cfg-definition time, well before ``SimulationApp``
exists, so ``class_type`` references the implementation only as a lazily-resolved string
(plus a ``TYPE_CHECKING``-only import for static typing) instead of a live class -- a live
reference would force-import ``velocity_command.py`` (and its ``isaaclab.assets``/
``isaaclab.managers.CommandTerm`` dependencies) at that same early point.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.envs.mdp.commands import UniformVelocityCommandCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from .velocity_command import TwipVelocityCommand

PURPLE_ARROW_X_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/Command/twip_yaw_velocity",
    markers={
        "arrow": sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/arrow_x.usd",
            scale=(0.3, 0.5, 0.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.0, 0.8)),
        )
    },
)
"""Configuration for the purple arrow marker (along x-direction), used for the yaw-rate command."""


@configclass
class TwipVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`TwipVelocityCommand`."""

    class_type: type[TwipVelocityCommand] | str = "{DIR}.velocity_command:TwipVelocityCommand"

    yaw_vel_visualizer_cfg: VisualizationMarkersCfg = PURPLE_ARROW_X_MARKER_CFG
    """Configuration for the yaw-rate arrow marker."""

    base_sensor_name: str = "base"
    """PVA sensor giving the wheel axle in base_link axes (ground-truth velocity for the metrics and
    arrows)."""

    base_root_rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    """base_link's orientation relative to the articulation root (body_link), XYZW. Identity for the
    v2 robot (base_link, body_link and imu_link share axes). Used for the heading."""

    heading_hold: bool = True
    """Hold heading: the sampled yaw rate (omega_ref) moves a target heading, and the command's yaw
    rate is ``clip(omega_ref + heading_stiffness * wrap(target - heading), +-heading_max_rate)``. A
    zero yaw-rate command then holds heading, so drift from disturbances shows up in the command and
    the policy is rewarded for undoing it. Same law as TWIP-ROS2 twip_policy's ``heading_hold``."""

    heading_stiffness: float = 1.0
    """Heading error -> yaw-rate gain [1/s]; must equal twip_policy's ``heading_stiffness``."""

    heading_max_rate: float = 2.0
    """Bound on the commanded yaw rate [rad/s]; must equal twip_policy's ``heading_max_rate``."""

    max_heading_error: float = 0.5
    """Anti-windup: the target is kept within this of the heading [rad]; must equal twip_policy's
    ``heading_max_error``."""
