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
from isaaclab.sensors import PvaCfg, ImuCfg
from isaaclab.visualizers import VisualizerCfg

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
    """Configuration for the TWIP training scene."""

    # world
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )

    robot = TWIP_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # The TM151 IMU: imu sensor for gyro and acc, pva sensor for attitude and heading  
    pva = PvaCfg(prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/body_link/imu_link")
    imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/body_link/imu_link")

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
        scale=33.5,
        # min_delay_s=0.0,
        # max_delay_s=0.05,
    )


@configclass
class CommandsCfg:
    """Command terms for the MDP."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 20.0),
        rel_standing_envs=0.2,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-2.0, 2.0),
        ),
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # IMU raw data 
        imu_angular_velocity = ObsTerm(func=mdp.imu_ang_vel)
        imu_linear_acceleration = ObsTerm(func=mdp.imu_lin_acc)

        # attitude and heading from the IMU
        pva_orientation = ObsTerm(func=mdp.pva_orientation)
        projected_gravity = ObsTerm(func=mdp.pva_projected_gravity)

        # Kalman-filtered forward velocity v_x only (wheel model + gravity-compensated accelerometer)
        body_linear_velocity_x = ObsTerm(func=mdp.wheel_imu_lin_vel_x)

        # commands: [v_x, 0, w_z]
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

        # wheel joint velocities
        joint_vel = ObsTerm(func=mdp.joint_vel)

        # previous actions 
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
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
            "limit_angle": math.radians(40.0),
        },
    )


@configclass
class EventCfg:
    """Event terms for the MDP."""

    # -- startup: contact friction --

    # physics_material = EventTerm(
    #     func=mdp.randomize_rigid_body_material,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
    #         # Covers a range of indoor floor surfaces (low-friction to high-friction)
    #         "static_friction_range": (0.4, 1.2),
    #         "dynamic_friction_range": (0.3, 1.0),
    #         "restitution_range": (0.0, 0.05),
    #         "num_buckets": 64,
    #     },
    # )

    # # -- startup: mass / inertia --

    # randomize_body_mass = EventTerm(
    #     func=mdp.randomize_rigid_body_mass,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=["body_link"]),
    #         "mass_distribution_params": (0.8, 1.2), 
    #         "operation": "scale",
    #         "distribution": "uniform",
    #         "recompute_inertia": False, # randomized inertia separately
    #     },
    # )

    # randomize_wheel_mass = EventTerm(
    #     func=mdp.randomize_rigid_body_mass,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=["left_wheel_link", "right_wheel_link"]),
    #         "mass_distribution_params": (0.85, 1.15),
    #         "operation": "scale",
    #         "distribution": "uniform",
    #         "recompute_inertia": False,
    #     },
    # )

    # randomize_body_inertia = EventTerm(
    #     func=mdp.randomize_rigid_body_inertia,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg(
    #             "robot", body_names=["body_link", "left_wheel_link", "right_wheel_link"]
    #         ),
    #         "inertia_distribution_params": (0.75, 1.25),
    #         "operation": "scale",
    #         "diagonal_only": True,
    #     },
    # )

    # randomize_body_com = EventTerm(
    #     func=mdp.randomize_rigid_body_com,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names="body_link"),
    #         "com_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.015, 0.015)},
    #     },
    # )

    # # -- startup: actuation --

    # randomize_actuator_gains = EventTerm(
    #     func=mdp.randomize_actuator_gains,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", joint_names=["left_wheel_joint", "right_wheel_joint"]),
    #         # Damping acts as the effective velocity-tracking gain
    #         "damping_distribution_params": (0.7, 1.3),
    #         "operation": "scale",
    #         "distribution": "uniform",
    #     },
    # )

    # randomize_wheel_joint_params = EventTerm(
    #     func=mdp.randomize_joint_parameters,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", joint_names=["left_wheel_joint", "right_wheel_joint"]),
    #         # placeholder values, joint friction and armature are dependent on motor selection
    #         "friction_distribution_params": (0.0, 0.05),
    #         "armature_distribution_params": (0.0001, 0.001),
    #         "operation": "abs",
    #         "distribution": "uniform",
    #     },
    # )

    # -- reset --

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

    # -- interval: random disturbances during an episode --

    # push_robot = EventTerm(
    #     func=mdp.push_by_setting_velocity,
    #     mode="interval",
    #     interval_range_s=(4.0, 8.0),
    #     params={
    #         # Small random bumps (uneven floor, cable snag, being nudged)
    #         "velocity_range": {"x": (-0.1, 0.1), "y": (-0.15, 0.15), "yaw": (-0.3, 0.3)},
    #     },
    # )



@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task (ground truth from the "base" PVA: base_link axes, see mdp/rewards.py)
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )

    # -- body orientation penalties
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0e-5)

    # -- joint penalties
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-8)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1.0e-4)

    # -- termination penalties
    terminated = RewTerm(func=mdp.is_terminated, weight=-100.0)


##
# Environment configuration
##


@configclass
class TwipEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene = TwipSceneCfg(num_envs=4096, env_spacing=1.5)
    # Basic settings
    observations = ObservationsCfg()
    actions = ActionsCfg()
    commands =CommandsCfg()
    # MDP settings
    terminations = TerminationsCfg()
    events = EventCfg()
    rewards = RewardsCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # 100 Hz physics, 50 Hz control
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0
        # viewer settings (env_cfg.viewer is deprecated since Isaac Lab 3.0)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(5.0, 0.0, 5.0), lookat=(0.0, 0.0, 0.0))
        # simulation settings
        self.sim.dt = 1 / 100.0
        # update sensors every physics step: the IMU's acceleration is a finite difference over its
        # last update, so lazy (read-time) updates would difference across a whole control step
        # while dividing by the physics dt (decimation x too large)
        self.scene.lazy_sensor_update = False



@configclass
class TwipEnvCfg_PLAY(TwipEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.0
        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushes; keep the startup mass/friction/etc. DR so play still
        # exercises a randomly sampled physical instance of the robot
        # self.events.push_robot = None

        # Commands available during play
        self.curriculum = None
        # self.commands.base_velocity.ranges.lin_vel_x = (-0.4, 0.4)
        # self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # run indefinitely during play: disable the time-out termination
        self.terminations.time_out = None