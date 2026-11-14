
# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Universal Robots.
Reference: https://github.com/ros-industrial/universal_robot
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# source/Twip/assets/twip.usd (git-lfs), relative to this file so the repo works on any machine.
_ASSETS_DIR = Path(__file__).resolve().parents[4] / "assets"

TWIP_CFG = ArticulationCfg(

# Where is the USD file for this robot?
spawn=sim_utils.UsdFileCfg(
    usd_path=str(_ASSETS_DIR / "v2" / "twip.usd"),
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=100.0,
            max_angular_velocity=100.0,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, 
            solver_position_iteration_count=8, 
            solver_velocity_iteration_count=0
        ),
    ),
# What is its initial position of the robot, and its joints?
    init_state=ArticulationCfg.InitialStateCfg(
        # The articulation root is body_link, 0.05 m above the wheel axle (wheel joints at z=-0.05 in
        # body_link, wheel radius 0.05): spawn it at 0.10 so the wheels just touch the ground. Lower,
        # the wheels start buried and PhysX depenetrates them at up to max_depenetration_velocity,
        # which at small physics steps launches the robot.
        pos=(0.0, 0.0, 0.10),
        joint_pos={
            "left_wheel_joint": 0.0,
            "right_wheel_joint": 0.0,
        },
    ),
# What parts of the robot move, and how stiff / damped are they?
    actuators={
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=["left_wheel_joint","right_wheel_joint"],
            effort_limit_sim=21.0,
            velocity_limit_sim=33.5,
            stiffness=0.0,
            damping=10.0,
        ),
    }
)
