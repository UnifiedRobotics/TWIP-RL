# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.sensors import ImuCfg

from . import mdp

##
# Pre-defined configs
##

from .twip_articu_cfg import TWIP_CFG  # isort:skip

##
# Scene definition
##


@configclass
class TwipSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # world
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )

    # robot
    robot = TWIP_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/Geometry/world/chassis_link/body_link/imu_link")

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=5000.0),
    )


##
# MDP settings
##

@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_velocity = mdp.JointVelocityActionCfg(
        asset_name="robot", 
        joint_names=["left_wheel_joint", "right_wheel_joint"], 
        scale=30.0
    )


@configclass
class CommandsCfg:
    """Command terms for the MDP."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), 
            lin_vel_y=(0.0, 0.0), 
            ang_vel_z=(0.0, 0.0), 
        ),
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # body orientation
        imu_angular_velocity = ObsTerm(func=mdp.imu_ang_vel, noise=Unoise(n_min=-0.001, n_max=0.001), params={"asset_cfg": SceneEntityCfg("imu")})
        imu_linear_acceleration = ObsTerm(func=mdp.imu_lin_acc, noise=Unoise(n_min=-0.001, n_max=0.001), params={"asset_cfg": SceneEntityCfg("imu")})

        # lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.001, n_max=0.001), params={"asset_cfg": SceneEntityCfg("robot")})

        lin_vel = ObsTerm(
            func=mdp.kalman_body_lin_vel,
            noise=Unoise(n_min=-0.001, n_max=0.001),
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=["left_wheel_joint", "right_wheel_joint"]),
                "imu_cfg": SceneEntityCfg("imu"),
                "wheel_radius": 0.05,
            },
        )

        # commands
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

        # joint states
        joint_pos = ObsTerm(func=mdp.joint_pos, noise=Unoise(n_min=-0.001, n_max=0.001))
        joint_vel = ObsTerm(func=mdp.joint_vel, noise=Unoise(n_min=-0.001, n_max=0.001))

        # previous action
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = True # change to True if you want to add noise to the observations
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # Robot falls over
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "limit_angle": math.radians(35.0),
        },
    )


@configclass
class EventCfg:
    """Configuration for events."""

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {
                "x": (-0.1, 0.1), 
                "y": (-0.1, 0.1), 
                "yaw": (-math.pi, math.pi)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (-0.2, 0.2),
            "velocity_range": (0.0, 0.0),
        },
    )



@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task
    track_lin_vel_y = RewTerm(
        func=mdp.track_lin_vel_y_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.pow(0.2, 2)}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.2, params={"command_name": "base_velocity", "std": math.pow(0.2, 2)}
    )   

    # -- body orientation penalties
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0e-5)

    # -- joint penalties
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-5)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-5.0e-3)

    # -- termination penalties
    terminated = RewTerm(func=mdp.is_terminated, weight=-50.0)


CURRICULUM_LIN_VEL_Y_INCREMENT = 0.2
CURRICULUM_LIN_VEL_Y_MAX = 1.0
CURRICULUM_STEPS_PER_STAGE = 20000

@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP.

    Ramps the commanded forward-velocity range out by ``CURRICULUM_LIN_VEL_Y_INCREMENT``
    every ``CURRICULUM_STEPS_PER_STAGE`` steps, up to +/- ``CURRICULUM_LIN_VEL_Y_MAX``.
    """

    # num_stages = round(CURRICULUM_LIN_VEL_Y_MAX / CURRICULUM_LIN_VEL_Y_INCREMENT)

    # for stage in range(num_stages):
    #     limit = round(CURRICULUM_LIN_VEL_Y_INCREMENT * (stage + 1), 2)

    #     locals()[f"command_stage_{stage + 1}"] = CurrTerm(
    #         func=mdp.modify_term_cfg,
    #         params={
    #             "address": "commands.base_velocity.ranges.lin_vel_y",
    #             "modify_fn": mdp.set_curr_param,
    #             "modify_params": {
    #                 "value": (-limit, limit),
    #                 "start_step": stage * CURRICULUM_STEPS_PER_STAGE,
    #             },
    #         },
    #     )

    # del num_stages, stage, limit

    command_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_velocity.ranges.lin_vel_y",
            "modify_fn": mdp.set_curr_param,
            "modify_params": {
                "value": (-0.5, 0.5),
                "start_step": 0
            }
        }
    )
  


##
# Environment configuration
##


@configclass
class TwipEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene = TwipSceneCfg(num_envs=4096, env_spacing=1.0)
    # Basic settings
    observations = ObservationsCfg()
    actions = ActionsCfg()
    commands =CommandsCfg()
    # MDP settings
    terminations = TerminationsCfg()
    events = EventCfg()
    rewards = RewardsCfg()
    curriculum = CurriculumCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0
        # viewer settings
        self.viewer.eye = (5.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 60.0


@configclass
class TwipEnvCfg_PLAY(TwipEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 4
        self.scene.env_spacing = 2.0
        # disable randomization for play
        self.observations.policy.enable_corruption = False

        # Commands available during play
        self.curriculum = None
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)