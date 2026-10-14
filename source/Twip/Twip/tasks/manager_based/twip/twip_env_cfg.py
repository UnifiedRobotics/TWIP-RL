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

    # applied with a per-episode random delay (deployed IMU -> estimator -> policy -> CAN -> motor
    # latency); rounded to whole physics steps
    joint_velocity = mdp.DelayedJointVelocityActionCfg(
        asset_name="robot",
        joint_names=["left_wheel_joint", "right_wheel_joint"],
        scale=30.0,
        min_delay_s=0.0,
        max_delay_s=0.05,
    )


@configclass
class CommandsCfg:
    """Command terms for the MDP."""

    base_velocity = mdp.TwipVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 20.0),
        rel_standing_envs=0.2,
        debug_vis=True,
        # zero until COMMAND_STAGE_1_STEP; CurriculumCfg widens them to half, then full range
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

        # Sensor terms come from the sensor sync (see TwipEnvCfg.sensor_sync): sampled every
        # physics step with a random per-episode delay, like the deployed state estimator.

        # body orientation
        imu_angular_velocity = ObsTerm(func=mdp.synced_imu_ang_vel, noise=Unoise(n_min=-0.001, n_max=0.001))
        imu_linear_acceleration = ObsTerm(func=mdp.synced_imu_lin_acc, noise=Unoise(n_min=-0.001, n_max=0.001))

        # tilt: the state estimator's gravity direction in the body frame (estimated, not ground truth)
        projected_gravity = ObsTerm(func=mdp.synced_projected_gravity)

        # Kalman-filtered forward velocity v_y only: v_z has no measurement and drifts
        lin_vel = ObsTerm(func=mdp.synced_lin_vel_y, noise=Unoise(n_min=-0.001, n_max=0.001))

        # commands
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

        # joint states
        joint_vel = ObsTerm(func=mdp.synced_joint_vel) #noise=Unoise(n_min=-1.5, n_max=1.5))

        # previous actions (oldest first), enough to cover the action delay so the policy can infer
        # what it has commanded but not yet felt; history_length is set in TwipEnvCfg.__post_init__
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
            # Small random bumps (uneven floor, cable snag, being nudged)
            "velocity_range": {"x": (-0.1, 0.1), "y": (-0.15, 0.15), "yaw": (-0.3, 0.3)},
        },
    )



@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task
    track_lin_vel_y = RewTerm(
        func=mdp.track_lin_vel_y_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.25}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )

    # -- body orientation penalties
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-0.001)

    # -- joint penalties
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-4)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1.0e-4)

    # -- termination penalties
    terminated = RewTerm(func=mdp.is_terminated, weight=-50.0)


# Curriculum stage boundaries [env steps]. The policy's exploration noise is reset at each one
# (TwipEnvCfg.policy_std_reset_steps, applied by scripts/skrl/train.py).
COMMAND_STAGE_1_STEP = 20_000  # zero commands -> half range
COMMAND_STAGE_2_STEP = 40_000  # half range -> full range
COMMAND_STAGE_3_STEP = 60_000  # full range -> smooth control
FULL_LIN_VEL_Y = (-0.8, 0.8)
FULL_ANG_VEL_Z = (-2.0, 2.0)


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    # Stage 1 - prioritize self balancing

    disable_action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "action_rate_l2",
            "weight": 0.0,
            "num_steps": 0
        }
    )

    disable_acc_dof = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "dof_acc_l2",
            "weight": 0.0,
            "num_steps": 0
        }
    )

    prioritize_flat_orientation = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "flat_orientation_l2",
            "weight": -0.01,
            "num_steps": 0
        }
    )


    # Stage 2 - half-range commands, prioritize velocity tracking

    command_lin_vel_half = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_velocity.ranges.lin_vel_y",
            "modify_fn": mdp.set_curr_param,
            "modify_params": {
                "value": (0.5 * FULL_LIN_VEL_Y[0], 0.5 * FULL_LIN_VEL_Y[1]),
                "start_step": COMMAND_STAGE_1_STEP,
                "end_step": COMMAND_STAGE_2_STEP,
            }
        }
    )

    command_ang_vel_half = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_velocity.ranges.ang_vel_z",
            "modify_fn": mdp.set_curr_param,
            "modify_params": {
                "value": (0.5 * FULL_ANG_VEL_Z[0], 0.5 * FULL_ANG_VEL_Z[1]),
                "start_step": COMMAND_STAGE_1_STEP,
                "end_step": COMMAND_STAGE_2_STEP,
            }
        }
    )

    prioritize_vel_tracking = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "flat_orientation_l2",
            "weight": -0.001,
            "num_steps": COMMAND_STAGE_1_STEP
        }
    )

    command_rel_standing_envs = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_velocity.rel_standing_envs",
            "modify_fn": mdp.set_curr_param,
            "modify_params": {
                "value": 0.02,
                "start_step": COMMAND_STAGE_1_STEP
            }
        }
    )

    command_rate = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_velocity.resampling_time_range",
            "modify_fn": mdp.set_curr_param,
            "modify_params": {
                "value": (1.0, 10.0),
                "start_step": COMMAND_STAGE_1_STEP
            }
        }
    )



    # Stage 3 - full-range commands, smoother control: enable action-rate and joint-acceleration penalties

    command_lin_vel_full = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_velocity.ranges.lin_vel_y",
            "modify_fn": mdp.set_curr_param,
            "modify_params": {"value": FULL_LIN_VEL_Y, "start_step": COMMAND_STAGE_2_STEP},
        }
    )

    command_ang_vel_full = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_velocity.ranges.ang_vel_z",
            "modify_fn": mdp.set_curr_param,
            "modify_params": {"value": FULL_ANG_VEL_Z, "start_step": COMMAND_STAGE_2_STEP},
        }
    )

    enable_action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "action_rate_l2",
            "weight": -0.01,
            "num_steps": COMMAND_STAGE_2_STEP
        }
    )

    enable_acc_dof = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "dof_acc_l2",
            "weight": -1.0e-7,
            "num_steps": COMMAND_STAGE_2_STEP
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
    # physics-rate sensor sampling, sensor delay and the deployed state estimator
    sensor_sync = mdp.TwipSensorSyncCfg(
        asset_cfg=SceneEntityCfg("robot", joint_names=["left_wheel_joint", "right_wheel_joint"]),
        imu_cfg=SceneEntityCfg("imu"),
        wheel_radius=0.05,
        min_obs_delay_s=0.0,
        max_obs_delay_s=1.0 / 60.0,
        # tilt_kp 2.0 + motion compensation: 1.9 deg mean tilt error while balancing and driving in
        # sim, vs 6.0 deg for kp 0.5 without it (scripts/tools/eval_tilt_estimator.py)
        tilt_kp=2.0,
        bias_ki=0.0,
        accel_gate=2.0,
        motion_comp=("forward", "turn", "lever_arm"),
    )
    # env steps at which train.py resets the policy's exploration noise (log-std) to its initial
    # value, so PPO explores the new task after each command-curriculum switch. () = never.
    policy_std_reset_steps: tuple[int, ...] = (COMMAND_STAGE_1_STEP, COMMAND_STAGE_2_STEP)

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings: 120 Hz physics, 60 Hz control (the deployed control rate)
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0
        # viewer settings
        self.viewer.eye = (5.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 120.0
        # observe as many past actions as can still be in flight under the action delay
        self.observations.policy.actions.history_length = mdp.action_history_length(
            self.actions.joint_velocity.max_delay_s, self.sim.dt, self.decimation
        )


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
        self.commands.base_velocity.ranges.lin_vel_y = (-0.4, 0.4)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # run indefinitely during play: disable the time-out termination
        self.terminations.time_out = None