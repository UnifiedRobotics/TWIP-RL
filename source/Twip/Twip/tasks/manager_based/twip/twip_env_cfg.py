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
    imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/chassis_link/body_link/imu_link")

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

    base_velocity = mdp.TwipVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        debug_vis=True,
        ranges=mdp.TwipVelocityCommandCfg.Ranges(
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
        joint_pos = ObsTerm(func=mdp.joint_pos) #noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel) #noise=Unoise(n_min=-1.5, n_max=1.5))

        # previous action
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False # change to True if you want to add noise to the observations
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
    """Configuration for events.

    The "startup" terms below implement domain randomization (DR) to help bridge the
    sim-to-real gap: each of the parallel envs is given its own, independently sampled
    set of physical properties (friction, mass, center of mass, inertia, actuator/joint
    characteristics) once at construction time, so a single policy is trained across a
    whole distribution of slightly different "robots" instead of one nominal one.

    Body names (from ``twip.usd`` / ``base.usda``): ``chassis_link`` (articulation root,
    holds the two wheels), ``body_link`` (the fixed-to-chassis pendulum torso carrying the
    battery/electronics -- dominates the balance dynamics), ``left_wheel_link`` /
    ``right_wheel_link`` (the two driven wheels).
    """

    # -- startup: contact friction --

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            # Covers a range of indoor floor surfaces (e.g. low-friction tile/laminate
            # up to high-friction carpet). The wheels are what actually contact the
            # ground, but assigning to all bodies is harmless and also covers the rare
            # case where the pendulum tips and grazes the floor before termination.
            "static_friction_range": (0.4, 1.2),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.05),
            "num_buckets": 64,
        },
    )

    # -- startup: mass / inertia --

    randomize_body_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["chassis_link", "body_link"]),
            # +/-20% multiplicative, e.g. an unmodeled battery/payload or manufacturing
            # tolerance. These bodies dominate the inverted-pendulum dynamics.
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
            # Inertia is randomized independently below (decorrelated from mass), so
            # skip the automatic mass-ratio inertia rescale here.
            "recompute_inertia": False,
        },
    )

    randomize_wheel_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_wheel_link", "right_wheel_link"]),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": False,
        },
    )

    randomize_body_inertia = EventTerm(
        func=mdp.randomize_rigid_body_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["chassis_link", "body_link", "left_wheel_link", "right_wheel_link"]
            ),
            # Independent +/-25% on the diagonal inertia terms: captures uncertainty in
            # mass *distribution* (not just total mass), e.g. where the battery actually
            # sits inside body_link.
            "inertia_distribution_params": (0.75, 1.25),
            "operation": "scale",
            "diagonal_only": True,
        },
    )

    randomize_body_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body_link"),
            # Small offset of the pendulum's center of mass -- changes its effective
            # length and thus the balance controller's required gain. This is one of
            # the single biggest sim-to-real levers for a TWIP.
            "com_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.015, 0.015)},
        },
    )

    # -- startup: actuation --

    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["left_wheel_joint", "right_wheel_joint"]),
            # The wheel actuators are velocity-controlled (stiffness=0); damping acts as
            # the effective velocity-tracking gain, which varies with motor/driver/
            # gearbox characteristics on real hardware.
            "damping_distribution_params": (0.7, 1.3),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    randomize_wheel_joint_params = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["left_wheel_joint", "right_wheel_joint"]),
            # Dry (Coulomb) joint friction and armature (reflected rotor inertia) are
            # both unmodeled by default and are dominated by gearbox/motor choice on the
            # real robot. These starting ranges are a reasonable placeholder -- tighten
            # them with real system-identification data once available.
            "friction_distribution_params": (0.0, 0.05),
            "armature_distribution_params": (0.0001, 0.001),
            "operation": "abs",
            "distribution": "uniform",
        },
    )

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

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 8.0),
        params={
            # Small random bumps (uneven floor, cable snag, being nudged) on top of the
            # balance task -- encourages robustness rather than overfitting to a
            # perfectly smooth, undisturbed simulation.
            "velocity_range": {"x": (-0.1, 0.1), "y": (-0.15, 0.15), "yaw": (-0.3, 0.3)},
        },
    )



@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task
    track_lin_vel_y = RewTerm(
        func=mdp.track_lin_vel_y_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.3}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )   

    # -- body orientation penalties
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0e-5)

    # -- joint penalties
    # dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-5)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-5.0e-4)

    # -- termination penalties
    terminated = RewTerm(func=mdp.is_terminated, weight=-50.0)


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    vel_command_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_velocity.ranges.lin_vel_y",
            "modify_fn": mdp.set_curr_param,
            "modify_params": {
                "value": (-1.0, 1.0),
                "start_step": 0
            }
        }
    )

    ang_command_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_velocity.ranges.ang_vel_z",
            "modify_fn": mdp.set_curr_param,
            "modify_params": {
                "value": (-2.0, 2.0),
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
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.0
        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushes; keep the startup mass/friction/etc. DR so play still
        # exercises a randomly sampled physical instance of the robot
        self.events.push_robot = None

        # Commands available during play
        self.curriculum = None
        self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-2.0, 2.0)

        # run indefinitely during play: disable the time-out termination
        self.terminations.time_out = None