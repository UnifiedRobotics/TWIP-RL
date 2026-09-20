# SPDX-License-Identifier: BSD-3-Clause

"""Isolation test: spawns the Twip robot on a bare, lit ground plane (no background/warehouse
USD, no RTX lidar, no /imu publisher), publishes /clock, /joint_states and /odom (+ odom ->
base_link TF) from the Kalman filter's own estimate -- so the robot's motion can be
visualized in rviz2 (use_sim_time:=true) -- assembles the 17-dim
observation vector each control step from live sensor reads and the teleop command, runs the
trained policy on it, and applies the resulting action to the wheels -- isolating the full
observation-to-action loop (including the teleop command slot) from everything else in
launch_twip_isaacsim.py.
"""

import argparse
import math
import sys
from pathlib import Path

import torch

_ISAACSIM_ROOT = Path(__file__).resolve().parent.parent
_REPO_ROOT = _ISAACSIM_ROOT.parent.parent

sys.path.insert(0, str(_ISAACSIM_ROOT / "include"))
from sim_config import load_config  # noqa: E402

parser = argparse.ArgumentParser(description="Isolation test: Twip observation-to-action loop, driven by the trained policy.")
parser.add_argument("--headless", default=False, action="store_true")
parser.add_argument(
    "--config", type=str, default=None, help="Path to the isaacsim YAML config (default: cfg/twip.yaml)."
)
args, _ = parser.parse_known_args()

config_path = Path(args.config) if args.config else _ISAACSIM_ROOT / "cfg" / "twip.yaml"
cfg = load_config(config_path)

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

# Registers gym task IDs; also swaps SimulationManager for isaaclab_physx's PhysxManager.
# Must happen before any Articulation/physics-tensor state exists.
import Twip.tasks  # noqa: E402, F401

import isaacsim.core.api as core_api
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import DomeLight, GroundPlane

from clock_bridge import ClockBridge
from joint_state_bridge import JointStateBridge
from policy import TwipPolicy
from teleop import TwistSubscriber
from twip_imu import TwipImu
from wheel_drive import WheelDrive
from Twip.tasks.manager_based.twip.mdp.observations import WheelImuVelocityKalmanFilter
from Twip.utils import sim_time
from Twip.utils.ros_odom import OdomPublisher

app_utils.enable_extension("isaacsim.ros2.bridge")
simulation_app.update()

# Twip's own USD carries no ground plane.
GroundPlane("/World/ground_plane")
simulation_app.update()

# Matches TwipSceneCfg's DomeLightCfg.
dome_light = DomeLight("/World/Light")
dome_light.set_intensities([5000.0])
dome_light.set_colors([[0.9, 0.9, 0.9]])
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

jsb_cfg = cfg.get("joint_state_bridge", {})
articulation_root_path = f"{robot_prim_path}/{robot_cfg['articulation_root_path']}"
joint_state_bridge = JointStateBridge(
    articulation_root_path,
    joint_states_topic=jsb_cfg.get("joint_states_topic", "joint_states"),
    publish_odom=False,
)
joint_state_bridge.create()

# Publishes /clock: OdomPublisher stamps /odom and TF from it (via sim_time), so they line up
# with the OmniGraph-stamped /joint_states -- without it, rviz2 sees mismatched timestamps and
# can't resolve odom -> base_link against the robot's joint transforms.
clock_bridge = ClockBridge()
clock_bridge.create()

sim_context = core_api.SimulationContext(
    physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0, backend="torch", device="cpu"
)
simulation_app.update()

sim_context.reset()
simulation_app.update()
sim_context.play()
simulation_app.update()

policy_cfg = cfg["policy"]
device = policy_cfg.get("device", "cpu")

wheel_drive = WheelDrive(robot_prim_path, action_scale=policy_cfg.get("action_scale", 30.0))
twip_imu = TwipImu(
    wheel_drive.robot,
    root_link_name=robot_cfg["root_link_name"],
    imu_link_name=robot_cfg["imu_link_name"],
    device=device,
)
kalman_filter = WheelImuVelocityKalmanFilter(num_envs=1, device=device)

policy = TwipPolicy(
    agent_cfg_path=str(_REPO_ROOT / policy_cfg["agent_cfg"]),
    checkpoint=policy_cfg.get("checkpoint"),
    logs_root=str(_REPO_ROOT / policy_cfg["logs_root"]),
    obs_dim=policy_cfg.get("obs_dim", 17),
    action_dim=policy_cfg.get("action_dim", 2),
    device=device,
)

joint_state_bridge.describe()
clock_bridge.describe()

odom_pub = OdomPublisher(**cfg.get("odom", {}))
print("[INFO] Odometry publishing on /odom")

teleop_cfg = cfg.get("teleop", {})
teleop = TwistSubscriber(topic=teleop_cfg.get("topic", "/cmd_vel"))
print(f"[INFO] Teleop bridge listening on: {teleop_cfg.get('topic', '/cmd_vel')}")

PHYSICS_SUBSTEPS = 2
CONTROL_DT = (1.0 / 60.0) * PHYSICS_SUBSTEPS
WHEEL_RADIUS = 0.05
FALL_LIMIT_ANGLE_RAD = math.radians(40.0)

action = torch.zeros(1, 2, device=device)

frame_count = 0
try:
    while simulation_app.is_running():
        wheel_drive.apply_action(action[0])
        for _ in range(PHYSICS_SUBSTEPS):
            simulation_app.update()
            # Update the IMU reading once per physics substep, matching training's cadence.
            twip_imu.update(dt=1.0 / 60.0)
            sim_time.pump()
            odom_pub.broadcast_tf()

        ang_vel_b, lin_acc_b = twip_imu.ang_vel_b, twip_imu.lin_acc_b

        raw_joint_pos, raw_joint_vel = wheel_drive.get_joint_state()
        joint_pos = torch.as_tensor(raw_joint_pos, device=device, dtype=torch.float32)
        joint_vel = torch.as_tensor(raw_joint_vel, device=device, dtype=torch.float32)
        wheel_velocity = -joint_vel.mean(dim=-1) * WHEEL_RADIUS

        lin_vel = kalman_filter.update(accel_b=lin_acc_b, gyro_b=ang_vel_b, wheel_velocity=wheel_velocity, dt=CONTROL_DT)

        if kalman_filter.tilt_angle().item() > FALL_LIMIT_ANGLE_RAD:
            kalman_filter.reset()
            twip_imu.reset()

        teleop.spin()
        sim_time.pump()
        command = torch.tensor([[0.0, teleop.linear_x, teleop.angular_z]], device=device)

        obs = torch.cat([ang_vel_b, lin_acc_b, lin_vel, command, joint_pos, joint_vel, action], dim=-1)

        if frame_count % 30 == 0:
            av = ang_vel_b[0].tolist()
            la = lin_acc_b[0].tolist()
            lv = lin_vel[0].tolist()
            cmd = command[0].tolist()
            jp = joint_pos[0].tolist()
            jv = joint_vel[0].tolist()
            act = action[0].tolist()
            print(
                "Obs = {\n"
                f"    ang_vel.x = {av[0]:+.3f}   ang_vel.y = {av[1]:+.3f}   ang_vel.z = {av[2]:+.3f}\n"
                f"    lin_acc.x = {la[0]:+.3f}   lin_acc.y = {la[1]:+.3f}   lin_acc.z = {la[2]:+.3f}\n"
                f"    lin_vel.y = {lv[0]:+.3f}   lin_vel.z = {lv[1]:+.3f}\n"
                f"    cmd.x = {cmd[0]:+.3f}   cmd.y = {cmd[1]:+.3f}   cmd.z = {cmd[2]:+.3f}\n"
                f"    joint_pos.left = {jp[0]:+.3f}   joint_pos.right = {jp[1]:+.3f}\n"
                f"    joint_vel.left = {jv[0]:+.3f}   joint_vel.right = {jv[1]:+.3f}\n"
                f"    action.left = {act[0]:+.3f}   action.right = {act[1]:+.3f}\n"
                "}"
            )

        yaw_rate = ang_vel_b[0, 2].item()
        odom_pub.publish(kalman_filter, CONTROL_DT, yaw_rate)

        action = policy.act(obs)

        frame_count += 1
except KeyboardInterrupt:
    pass
finally:
    teleop.close()
    odom_pub.close()

sim_context.stop()
simulation_app.close()
