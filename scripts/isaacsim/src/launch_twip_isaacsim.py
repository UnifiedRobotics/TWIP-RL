# SPDX-License-Identifier: BSD-3-Clause

"""Loads the trained Twip PPO policy from its skrl checkpoint and runs it in a raw Isaac Sim
SimulationApp, bridging sensors, actuation, and odometry to ROS 2.

Spawns the robot and background environment USDs, builds the RTX lidar, joint-state/TF,
clock, IMU, and odometry bridges, then steps physics at 60 Hz with policy inference and
action application every 2 substeps (~30 Hz control). Reads --config for the isaacsim YAML
config (default: cfg/twip.yaml).
"""

import argparse
import math
import sys
from pathlib import Path

import torch

# Anchor paths off the isaacsim/ root and repo root.
_ISAACSIM_ROOT = Path(__file__).resolve().parent.parent
_REPO_ROOT = _ISAACSIM_ROOT.parent.parent

sys.path.insert(0, str(_ISAACSIM_ROOT / "include"))
from sim_config import load_config  # noqa: E402 -- no isaacsim/carb imports, safe pre-SimulationApp

# Robot-specific settings come from --config's YAML; flags here only control run mode.
parser = argparse.ArgumentParser(description="Run the trained Twip policy in raw Isaac Sim, bridged to ROS 2.")
parser.add_argument("--test", default=False, action="store_true", help="Exit after 10 control steps (smoke test).")
parser.add_argument("--headless", default=False, action="store_true", help="Run without a viewport window.")
parser.add_argument(
    "--config",
    type=str,
    default=None,
    help="Path to the isaacsim YAML config (default: cfg/twip.yaml under this isaacsim/ root).",
)
args, _ = parser.parse_known_args()

config_path = Path(args.config) if args.config else _ISAACSIM_ROOT / "cfg" / "twip.yaml"
cfg = load_config(config_path)

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

# Registers gym task IDs; also swaps SimulationManager for isaaclab_physx's PhysxManager.
# Must happen before any Articulation/physics-tensor state exists.
import Twip.tasks  # noqa: E402, F401

import carb
import isaacsim.core.api as core_api
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.storage.native import get_assets_root_path

from clock_bridge import ClockBridge
from joint_state_bridge import JointStateBridge
from rtx_lidar_bridge import RtxLidarBridge
from teleop import TwistSubscriber

from imu_bridge import ImuPublisher
from policy import TwipPolicy
from twip_imu import TwipImu
from wheel_drive import WheelDrive
from Twip.tasks.manager_based.twip.mdp.observations import WheelImuVelocityKalmanFilter
from Twip.utils import sim_time
from Twip.utils.ros_odom import OdomPublisher

# Enable the ROS 2 bridge so the RtxLidar*ROS2Publish* writers and rclpy are available.
app_utils.enable_extension("isaacsim.ros2.bridge")
simulation_app.update()

# Find the Isaac Sim assets root, needed to load the background environment.
assets_root_path = get_assets_root_path()
if assets_root_path is None:
    carb.log_error("Could not find Isaac Sim assets folder")
    simulation_app.close()
    sys.exit()

# Background environment provides the floor the robot stands on and the lidar scans.
environment_usd = cfg.get("environment", {}).get("usd", "")
if environment_usd:
    stage_utils.add_reference_to_stage(assets_root_path + environment_usd, "/background")
    simulation_app.update()

# Spawn the robot.
robot_cfg = cfg["robot"]
robot_prim_path = robot_cfg["prim_path"]
robot_usd = _REPO_ROOT / robot_cfg["usd_path"]
stage_utils.add_reference_to_stage(str(robot_usd), robot_prim_path)
simulation_app.update()

# Applies TWIP_CFG's rigid-body/articulation-root PhysX properties (twip_articu_cfg.py),
# which twip.usd does not carry on its own.
from isaaclab.sim import ArticulationRootPropertiesCfg, RigidBodyPropertiesCfg
from isaaclab.sim.schemas import modify_articulation_root_properties, modify_rigid_body_properties

_current_stage = stage_utils.get_current_stage(backend="usd")
modify_rigid_body_properties(
    robot_prim_path,
    RigidBodyPropertiesCfg(
        rigid_body_enabled=True,
        max_linear_velocity=100.0,
        max_angular_velocity=100.0,
        max_depenetration_velocity=5.0,
    ),
    stage=_current_stage,
)
modify_articulation_root_properties(
    robot_prim_path,
    ArticulationRootPropertiesCfg(
        enabled_self_collisions=True,
        solver_position_iteration_count=8,
        solver_velocity_iteration_count=0,
    ),
    stage=_current_stage,
)

# Author the lidar prim and apply elevation/channel-count settings, before setup_simulation().
lidar_cfg = cfg["lidar"]
lidar = RtxLidarBridge(
    prim_path=f"{robot_prim_path}/{robot_cfg['lidar_mount_relative_path']}/RtxLidar",
    config=lidar_cfg["config"],
    frame_id=lidar_cfg["frame_id"],
    tick_rate=lidar_cfg.get("tick_rate", 10.0),
    translation=tuple(lidar_cfg.get("translation_offset", (0.0, 0.0, 0.0))),
    elevation_range_deg=lidar_cfg.get("elevation_range_deg"),
    elevation_step_deg=lidar_cfg.get("elevation_step_deg"),
    debug_vis=lidar_cfg.get("debug_vis", True),
)
lidar.create()

# publish_odom=False: OdomPublisher below publishes odom/TF from the Kalman velocity
# estimate instead of ground truth.
jsb_cfg = cfg.get("joint_state_bridge", {})
articulation_root_path = f"{robot_prim_path}/{robot_cfg['articulation_root_path']}"
joint_state_bridge = JointStateBridge(
    articulation_root_path,
    base_frame_id=jsb_cfg.get("base_frame_id", "base_link"),
    odom_frame_id=jsb_cfg.get("odom_frame_id", "odom"),
    joint_states_topic=jsb_cfg.get("joint_states_topic", "joint_states"),
    publish_odom=jsb_cfg.get("publish_odom", False),
)
joint_state_bridge.create()

# Publishes /clock so simulation-time-stamped sensor data can be matched against TF by
# downstream ROS2 nodes running with use_sim_time:=true.
clock_bridge = ClockBridge()
clock_bridge.create()

# Uses SimulationContext instead of SimulationManager.setup_simulation(), since the latter
# was replaced above and no longer has that method.
sim_context = core_api.SimulationContext(
    physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0, backend="torch", device="cpu"
)
simulation_app.update()

# Create the render product and attach the ROS 2 writer, now that the sim is set up.
lidar.attach_writers()
simulation_app.update()

sim_context.reset()
simulation_app.update()
sim_context.play()
# An update() after play() is required before constructing any Articulation view, or its
# physics tensor entity fails to initialize.
simulation_app.update()

# Wraps the wheel joints for joint-state reads and policy-commanded velocity targets.
policy_cfg = cfg["policy"]
wheel_drive = WheelDrive(
    robot_prim_path,
    action_scale=policy_cfg.get("action_scale", 30.0),
)

# Raw IMU reading, replicating Isaac Lab's Imu sensor kernel against the same Articulation.
twip_imu = TwipImu(
    wheel_drive.robot,
    root_link_name=robot_cfg["root_link_name"],
    imu_link_name=robot_cfg["imu_link_name"],
    device=policy_cfg.get("device", "cpu"),
)

# Same Kalman filter/orientation estimator class the policy was trained against
# (mdp/observations.py), reused unmodified at num_envs=1.
kalman_filter = WheelImuVelocityKalmanFilter(num_envs=1, device=policy_cfg.get("device", "cpu"))

# Loads the trained checkpoint's raw weights directly for inference.
policy = TwipPolicy(
    agent_cfg_path=str(_REPO_ROOT / policy_cfg["agent_cfg"]),
    checkpoint=policy_cfg.get("checkpoint"),
    logs_root=str(_REPO_ROOT / policy_cfg["logs_root"]),
    obs_dim=policy_cfg.get("obs_dim", 17),
    action_dim=policy_cfg.get("action_dim", 2),
    device=policy_cfg.get("device", "cpu"),
)

lidar.describe()
joint_state_bridge.describe()
clock_bridge.describe()

# Always listen on the configured topic, regardless of who's publishing it.
teleop_cfg = cfg.get("teleop", {})
teleop = TwistSubscriber(topic=teleop_cfg.get("topic", "/cmd_vel"))
print(f"[INFO] Teleop bridge listening on: {teleop_cfg.get('topic', '/cmd_vel')}")

odom_pub = OdomPublisher(**cfg.get("odom", {}))
print("[INFO] Odometry publishing on /odom")

imu_pub = ImuPublisher(**cfg.get("imu", {}))
print("[INFO] IMU publishing on /imu")

# Policy runs once every 2 physics steps (~30 Hz control), holding the action constant
# across both substeps.
PHYSICS_SUBSTEPS = 2
CONTROL_DT = (1.0 / 60.0) * PHYSICS_SUBSTEPS
WHEEL_RADIUS = 0.05  # matches mdp.kalman_body_lin_vel's default
# Tilt threshold matching training's termination condition; crossing it resets the Kalman
# filter's orientation/velocity estimate.
FALL_LIMIT_ANGLE_RAD = math.radians(40.0)

device = policy_cfg.get("device", "cpu")
action = torch.zeros(1, 2, device=device)

frame_count = 0
try:
    while simulation_app.is_running():
        # Apply the action decided last step, then hold it constant across PHYSICS_SUBSTEPS
        # physics steps.
        wheel_drive.apply_action(action[0])
        for _ in range(PHYSICS_SUBSTEPS):
            simulation_app.update()
            # Update the IMU reading once per physics substep, matching training's cadence.
            twip_imu.update(dt=1.0 / 60.0)
            # Republish TF each physics substep, reusing the last computed pose with a
            # freshly-pumped /clock timestamp.
            sim_time.pump()
            odom_pub.broadcast_tf()

        ang_vel_b, lin_acc_b = twip_imu.ang_vel_b, twip_imu.lin_acc_b

        # get_dof_positions/velocities return shape (1, 2): one row per Articulation
        # instance, one column per requested DOF.
        raw_joint_pos, raw_joint_vel = wheel_drive.get_joint_state()
        joint_pos = torch.as_tensor(raw_joint_pos, device=device, dtype=torch.float32)
        joint_vel = torch.as_tensor(raw_joint_vel, device=device, dtype=torch.float32)

        # A positive joint velocity rolls the robot backward; negate for a forward-positive
        # measurement, matching mdp.kalman_body_lin_vel.
        wheel_velocity = -joint_vel.mean(dim=-1) * WHEEL_RADIUS

        lin_vel = kalman_filter.update(accel_b=lin_acc_b, gyro_b=ang_vel_b, wheel_velocity=wheel_velocity, dt=CONTROL_DT)

        if kalman_filter.tilt_angle().item() > FALL_LIMIT_ANGLE_RAD:
            kalman_filter.reset()
            twip_imu.reset()
            print(
                f"[INFO] Fall detected (tilt > {math.degrees(FALL_LIMIT_ANGLE_RAD):.0f} deg) "
                "-- resetting Kalman filter/orientation estimate."
            )

        teleop.spin()
        sim_time.pump()
        command = torch.tensor([[0.0, teleop.linear_x, teleop.angular_z]], device=device)

        # Legacy 17-value layout (30 Hz checkpoints up to 2026-09-04). Newer checkpoints observe v_y
        # only plus an action history and a physics-rate estimator; run those through TWIP-ROS2
        # (twip_isaacsim_bridge + twip_policy), which picks the layout from the checkpoint.
        obs = torch.cat([ang_vel_b, lin_acc_b, lin_vel, command, joint_pos, joint_vel, action], dim=-1)
        action = policy.act(obs)

        yaw_rate = ang_vel_b[0, 2].item()
        odom_pub.publish(kalman_filter, CONTROL_DT, yaw_rate)
        imu_pub.publish(ang_vel_b, lin_acc_b, kalman_filter)

        frame_count += 1
        if args.test and frame_count >= 10:
            break
except KeyboardInterrupt:
    pass
finally:
    teleop.close()
    odom_pub.close()
    imu_pub.close()

# Cleanup and shutdown.
sim_context.stop()
simulation_app.close()