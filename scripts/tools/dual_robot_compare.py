"""Two Twips in one Isaac Lab simulation: the gym env robot vs. the ROS 2 deployment, side by side.

  robot "isaaclab": the registered gym env (Twip-Locomotion-Play) robot. Its sensor sync, estimator
                    and observations are exactly training's; the policy runs in this process.
  robot "ros":      a second Twip in the same scene (2 m to the side), driven by the ROS 2 stack.
                    This script is its "hardware", like twip_isaacsim_bridge: every physics step it
                    publishes /clock, /joint_states then /imu (post-step, the same step) and applies
                    the latest /joint_commands (zero after 0.5 s without one). The ROS side runs
                    unchanged: state_estimator, twip_policy, teleop, twist_mux.

Both robots are held upright at their spawn poses until the ROS policy is running (first /joint_commands
+ 1 s), then released at the same instant with both estimators reset, so neither starts from a fall.
Both follow the same /cmd_vel. Startup randomization and pushes are off, so both robots are
physically identical. Env resets are off too (an env reset would also teleport the ROS robot); each
robot respawns upright on its own after a real fall (tilt > 40 deg for 1 s); the ROS robot's respawn
also calls /state_estimator/reset and /twip_policy/enable, like the bridge.

Recording (written on exit to --out): <stamp>_isaaclab.npz and <stamp>_ros.npz, with
  phys_*  every physics step: time, true position, orientation (xyzw), body linear/angular velocity,
          lean (+ forward) and tilt [deg], wheel position/velocity/velocity target, IMU gyro/accel
  ctrl_*  every control step: time, command, estimated gravity / lean / v_y (+ observation, action for
          "isaaclab"; for "ros" from /body_states, with the gyro/accel it carried)
  cmd_*   "ros" only: every /joint_commands (receive sim time, stamp, action = velocity / scale)
  falls   sim times of respawns

Run (shell with ROS 2 and the workspace sourced, Isaac Lab venv):
    python scripts/tools/dual_robot_compare.py --checkpoint logs/skrl/twip/<run>/checkpoints/best_agent.pt
and the ROS stack without its own simulator:
    ros2 launch twip bringup.launch.py use_sim_time:=true start_sim:=false control_rate:=60 \\
        checkpoint:=<same checkpoint, absolute path> gamepad:=ps4
Stop with Ctrl-C (or --duration); the recordings are also autosaved every --autosave sim seconds.
"""

import argparse
import os
import time
from datetime import datetime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True, help="policy checkpoint for the Isaac Lab robot")
parser.add_argument("--spacing", type=float, default=2.0, help="lateral distance of the ROS robot [m]")
parser.add_argument("--duration", type=float, default=0.0, help="stop after this many sim seconds (0 = Ctrl-C)")
parser.add_argument("--out", default="logs/dual_robot", help="output directory for the .npz recordings")
parser.add_argument("--realtime", action="store_true", default=True,
                    help="pace the simulation to wall-clock time, like the bridge (the ROS nodes run on wall time)")
parser.add_argument("--autosave", type=float, default=30.0, help="rewrite the recordings every N sim seconds (0 = off)")
parser.add_argument("--pace-per-step", action="store_true",
                    help="pace to wall time every physics step (messages spaced like the bridge) instead of every "
                         "control step (the two substeps' messages then go out in a burst)")
parser.add_argument("--ros-inprocess", action="store_true",
                    help="diagnostic: drive the second robot with an in-process copy of the ROS pipeline "
                         "(twip_state_estimator.estimation + twip_controller obs layout + policy) instead of ROS "
                         "messages; no ROS stack needed")
parser.add_argument("--inprocess-delay", type=int, default=2, help="physics steps from IMU sample to command (in-process)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402

app_utils.enable_extension("isaacsim.ros2.bridge")  # before rclpy is imported

import math  # noqa: E402
import sys  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
import torch  # noqa: E402
from builtin_interfaces.msg import Time  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402
from sensor_msgs.msg import Imu, JointState  # noqa: E402
from std_srvs.srv import SetBool, Trigger  # noqa: E402
from twip_msgs.msg import StateEstimate  # noqa: E402

import Twip.tasks  # noqa: E402,F401
from isaaclab.sensors import ImuCfg  # noqa: E402
from Twip.tasks.manager_based.twip.mdp import observations as twip_obs  # noqa: E402
from Twip.tasks.manager_based.twip.twip_articu_cfg import TWIP_CFG  # noqa: E402
from Twip.tasks.manager_based.twip.twip_env_cfg import TwipEnvCfg_PLAY  # noqa: E402

sys.path.insert(0, os.path.expanduser("~/ros2_ws/src/TWIP-ROS2/twip_controller"))
from twip_controller.policy import TwipPolicy  # noqa: E402
from twip_controller.obs_layout import find_env_yaml, load_layout, projected_gravity  # noqa: E402

sys.path.insert(0, os.path.expanduser("~/ros2_ws/src/TWIP-ROS2/twip_state_estimator"))
import yaml  # noqa: E402
from twip_state_estimator.estimation import (  # noqa: E402
    OrientationEstimator, WheelImuVelocityKalmanFilter, imu_motion_acceleration, wheel_forward_speed)

WHEELS = ["left_wheel_joint", "right_wheel_joint"]
SENSOR_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)

# ------------------------------------------------------------------ environment: two robots, one world
cfg = TwipEnvCfg_PLAY()
cfg.scene.num_envs = 1
cfg.scene.robot_ros = TWIP_CFG.replace(
    prim_path="{ENV_REGEX_NS}/RobotRos", init_state=TWIP_CFG.init_state.replace(pos=(0.0, args.spacing, 0.05))
)
cfg.scene.imu_ros = ImuCfg(prim_path="{ENV_REGEX_NS}/RobotRos/Geometry/base_link/chassis_link/body_link/imu_link")
for name in ("physics_material", "randomize_body_mass", "randomize_wheel_mass", "randomize_body_inertia",
             "randomize_body_com", "randomize_actuator_gains", "randomize_wheel_joint_params", "push_robot"):
    setattr(cfg.events, name, None)
cfg.events.reset_base.params["pose_range"] = {}  # spawn exactly at the default pose, like the ROS robot
cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
cfg.terminations.bad_orientation = None
cfg.terminations.time_out = None
cfg.curriculum = None
cfg.commands.base_velocity.resampling_time_range = (1e9, 1e9)  # commands come from /cmd_vel
cfg.commands.base_velocity.rel_standing_envs = 0.0

env = gym.make("Twip-Locomotion-Play", cfg=cfg)
base = env.unwrapped
dt = base.physics_dt
robot_a, robot_b = base.scene["robot"], base.scene["robot_ros"]
imu_b = base.scene["imu_ros"]
wid_a, _ = robot_a.find_joints(WHEELS, preserve_order=True)
wid_b, _ = robot_b.find_joints(WHEELS, preserve_order=True)
policy = TwipPolicy(args.checkpoint)
action_scale = float(cfg.actions.joint_velocity.scale)


# ------------------------------------------------------------------ helpers
def lean_tilt(proj_g):
    """(lean about the axle, + forward; tilt from upright) [deg] from gravity in the body frame."""
    g = proj_g[0]
    lean = math.degrees(math.atan2(float(g[1]), float(-g[2])))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))
    return lean, tilt


def truth(robot, wid):
    d = robot.data
    pg = d.projected_gravity_b.torch
    lean, tilt = lean_tilt(pg)
    return {
        "pos": d.root_pos_w.torch[0].cpu().numpy(), "quat": d.root_quat_w.torch[0].cpu().numpy(),
        "lin_vel_b": d.root_lin_vel_b.torch[0].cpu().numpy(), "ang_vel_b": d.root_ang_vel_b.torch[0].cpu().numpy(),
        "lean": lean, "tilt": tilt,
        "wheel_pos": d.joint_pos.torch[0, wid].cpu().numpy(), "wheel_vel": d.joint_vel.torch[0, wid].cpu().numpy(),
        "wheel_target": d.joint_vel_target.torch[0, wid].cpu().numpy(),
    }


def stamp(t: float) -> Time:
    sec = int(t)
    return Time(sec=sec, nanosec=int(round((t - sec) * 1e9)) % 1_000_000_000)


def respawn(robot, wid):
    ids = torch.tensor([0], device=base.device)
    pose = robot.data.default_root_pose.torch.clone()
    pose[:, :3] += base.scene.env_origins
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=base.device), env_ids=ids)
    jp = robot.data.default_joint_pos.torch.clone()
    robot.write_joint_state_to_sim_index(position=jp, velocity=torch.zeros_like(jp), env_ids=ids)


class Recorder:
    """Named streams of per-sample dicts, saved as <stream>_<field> arrays (one row per sample)."""

    def __init__(self):
        self.streams = {"phys": [], "ctrl": []}
        self.falls = []

    @property
    def phys(self):
        return self.streams["phys"]

    @property
    def ctrl(self):
        return self.streams["ctrl"]

    def add(self, stream, row):
        self.streams.setdefault(stream, []).append(row)

    def save(self, path):
        out = {"falls": np.array(self.falls), "release_t": np.array(released["t"] if released["t"] is not None else np.nan)}
        for prefix, rows in self.streams.items():
            keys = sorted({k for r in rows for k in r})
            for k in keys:
                shape = next(np.shape(r[k]) for r in rows if k in r)
                out[f"{prefix}_{k}"] = np.array([np.asarray(r[k], dtype=float) if k in r else np.full(shape, np.nan)
                                                 for r in rows])
        np.savez_compressed(path, **out)
        return path


rec_a, rec_b = Recorder(), Recorder()


# ------------------------------------------------------------------ ROS side of the "ros" robot
class RosRobot(Node):
    def __init__(self):
        super().__init__("dual_robot_compare")
        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.js_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.imu_pub = self.create_publisher(Imu, "/imu", 10)
        self._cmd = (0.0, 0.0)
        self._cmd_rx = -1e9
        self.target = np.zeros(2)
        self.target_rx = -1e9
        self.first_cmd_t = None
        self.sim_time = 0.0
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        self.create_subscription(JointState, "/joint_commands", self._on_joint_cmd, SENSOR_QOS)
        self.create_subscription(StateEstimate, "/body_states", self._on_body_state, SENSOR_QOS)
        self.reset_cli = self.create_client(Trigger, "/state_estimator/reset")
        self.enable_cli = self.create_client(SetBool, "/twip_policy/enable")

    def _on_cmd(self, msg):
        self._cmd = (msg.linear.x, msg.angular.z)
        self._cmd_rx = self.sim_time

    @property
    def cmd(self):
        """The current command as twip_policy sees it: zero once /cmd_vel is older than its cmd_vel_timeout
        (0.5 s), so both robots always get the same command."""
        return self._cmd if self.sim_time - self._cmd_rx <= 0.5 else (0.0, 0.0)

    def _on_joint_cmd(self, msg):
        try:
            self.target = np.array([msg.velocity[msg.name.index(n)] for n in WHEELS])
        except ValueError:
            return
        self.target_rx = self.sim_time
        if self.first_cmd_t is None:
            self.first_cmd_t = self.sim_time
        rec_b.add("cmd", {"t": self.sim_time, "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                          "action": self.target / action_scale})

    def _on_body_state(self, msg):
        q = msg.orientation
        g = np.array([-2 * (q.x * q.z - q.y * q.w), -2 * (q.y * q.z + q.x * q.w), -(1 - 2 * (q.x * q.x + q.y * q.y))])
        rec_b.add("ctrl", {"t": self.sim_time,
                           "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                           "est_gravity": g, "est_lean": math.degrees(math.atan2(g[1], -g[2])),
                           "est_v_y": msg.linear_velocity.y, "est_v_z": msg.linear_velocity.z,
                           "gyro": [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z],
                           "accel": [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z],
                           "command": [0.0, *self.cmd]})

    def publish_step(self, t, wheel_pos, wheel_vel, gyro, accel):
        st = stamp(t)
        self.clock_pub.publish(Clock(clock=st))
        js = JointState()
        js.header.stamp = st
        js.name = WHEELS
        js.position = [float(x) for x in wheel_pos]
        js.velocity = [float(x) for x in wheel_vel]
        self.js_pub.publish(js)
        imu = Imu()
        imu.header.stamp = st
        imu.header.frame_id = "imu_link"
        imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = (float(x) for x in gyro)
        imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = (float(x) for x in accel)
        imu.orientation_covariance[0] = -1.0
        self.imu_pub.publish(imu)

    def wheel_target(self):
        return self.target if self.sim_time - self.target_rx <= 0.5 else np.zeros(2)

    def reset_stack(self):
        if self.reset_cli.service_is_ready():
            self.reset_cli.call_async(Trigger.Request())
        if self.enable_cli.service_is_ready():
            self.enable_cli.call_async(SetBool.Request(data=True))


rclpy.init() if not rclpy.ok() else None
ros = RosRobot()


class InProcessRos:
    """The deployed estimator + policy, run in-process at physics rate (as tools/lockstep_eval.py does)."""

    def __init__(self):
        with open(os.path.expanduser("~/ros2_ws/src/TWIP-ROS2/twip/config/real/twip_real.yaml")) as f:
            self.se = yaml.safe_load(f)["state_estimator"]["ros__parameters"]
        self.mc = {t for t in self.se.get("motion_comp", []) if t}
        self.offset = np.array(self.se.get("imu_offset", [0.0, 0.0626, 0.087]))
        self.layout = load_layout(find_env_yaml(args.checkpoint), policy.action_dim)
        self.reset()

    def reset(self):
        se = self.se
        self.ori = OrientationEstimator(tilt_kp=float(se["tilt_kp"]), bias_ki=float(se["bias_ki"]),
                                        accel_gate=float(se["accel_gate"]))
        self.kf = WheelImuVelocityKalmanFilter(orientation=self.ori, process_noise_velocity=float(se["process_noise_velocity"]),
                                               process_noise_bias=float(se["process_noise_bias"]),
                                               measurement_noise=float(se["measurement_noise"]))
        self.past = np.zeros((self.layout.action_history, 2))
        self.prev_gyro = self.prev_qd = None
        self.pending = []  # (apply_at_step, action)
        self.target = np.zeros(2)

    def step(self, k, gyro, accel, qd, cmd):
        qd_mean = float(np.mean(qd))
        if not self.ori.orientation_initialized:
            self.ori.initialize_orientation_from_accel(accel)
        else:
            motion = None
            if self.mc:
                gd = np.zeros(3) if self.prev_gyro is None else (gyro - self.prev_gyro) / base.physics_dt
                wa = 0.0 if self.prev_qd is None else -(qd_mean - self.prev_qd) * 0.05 / base.physics_dt
                motion = imu_motion_acceleration(self.ori.q_wb, gyro, gd, wheel_forward_speed(qd_mean, gyro[0], 0.05),
                                                 wa - gd[0] * 0.05, self.offset, forward="forward" in self.mc,
                                                 turn="turn" in self.mc, lever_arm="lever_arm" in self.mc)
            self.ori.integrate_gyro(gyro, base.physics_dt, accel, motion)
        self.prev_gyro, self.prev_qd = gyro, qd_mean
        if k % 2 == 0:  # control tick
            lin_acc = self.ori.compensate_gravity(accel)
            v = self.kf.kalman_update(lin_acc[1:3], -qd_mean * 0.05, 2 * base.physics_dt)
            x, y, z, w = self.ori.q_wb
            g = projected_gravity(x, y, z, w)
            vals = {"gyro": gyro, "accel": accel, "vel_y": v[:1], "vel_yz": v, "gravity": g, "command": [0.0, *cmd],
                    "joint_vel": qd, "joint_pos": np.zeros(2), "actions": self.past.ravel()}
            obs = np.concatenate([np.asarray(vals[t.kind], float) for t in self.layout.terms])
            a = policy.act(obs).astype(float)
            self.past = np.roll(self.past, -1, 0)
            self.past[-1] = a
            self.pending.append((k + args.inprocess_delay, a))
            rec_b.add("ctrl", {"t": k * base.physics_dt, "stamp": k * base.physics_dt, "est_gravity": g,
                               "est_lean": math.degrees(math.atan2(g[1], -g[2])), "est_v_y": float(v[0]),
                               "gyro": gyro, "accel": accel, "command": [0.0, *cmd]})
            rec_b.add("cmd", {"t": (k + args.inprocess_delay - 1) * base.physics_dt, "stamp": k * base.physics_dt, "action": a})
        while self.pending and self.pending[0][0] <= k + 1:
            self.target = self.pending.pop(0)[1] * action_scale
        return self.target


inproc = InProcessRos() if args.ros_inprocess else None

# ------------------------------------------------------------------ per-physics-step hook
sim_step = 0
released = {"t": None}
fall_steps = {"a": 0, "b": 0}
wrap_b = {"pos": None, "unwrapped": None}
orig_update = base.scene.update


def unwrap_b(raw):
    if wrap_b["pos"] is None:
        wrap_b["unwrapped"] = raw.copy()
    else:
        wrap_b["unwrapped"] += (raw - wrap_b["pos"] + np.pi) % (2 * np.pi) - np.pi
    wrap_b["pos"] = raw.copy()
    return wrap_b["unwrapped"].copy()


def on_physics_step(dt: float):
    """Runs after every physics step (the env calls scene.update once per substep)."""
    global sim_step
    orig_update(dt)
    sim_step += 1
    t = sim_step * base.physics_dt
    ros.sim_time = t

    # ---- ROS robot: sensors out (joint states before IMU, same step), latest command in
    tb = truth(robot_b, wid_b)
    gyro = imu_b.data.ang_vel_b.torch[0].cpu().numpy()  # read every step: finite-difference window = 1 step
    accel = imu_b.data.lin_acc_b.torch[0].cpu().numpy()
    wheel_pos = unwrap_b(tb["wheel_pos"])
    ros.publish_step(t, wheel_pos, tb["wheel_vel"], gyro, accel)
    if args.pace_per_step:
        ahead = t - (time.monotonic() - wall0)
        if ahead > 0:
            time.sleep(ahead)
    for _ in range(6):  # drain queued callbacks (/joint_commands, /body_states, /cmd_vel, services)
        rclpy.spin_once(ros, timeout_sec=0.0)
    if inproc is not None:
        ros.first_cmd_t = 0.0 if ros.first_cmd_t is None else ros.first_cmd_t
        tgt = inproc.step(sim_step, gyro.astype(float), accel.astype(float), tb["wheel_vel"].astype(float), ros.cmd)
    else:
        tgt = ros.wheel_target()
    target = torch.tensor(tgt, device=base.device, dtype=torch.float32).unsqueeze(0)
    if released["t"] is None:
        # Hold both robots upright until the ROS policy has been running for 1 s, then release together.
        respawn(robot_a, wid_a)
        respawn(robot_b, wid_b)
        target = torch.zeros_like(target)
        if ros.first_cmd_t is not None and t - ros.first_cmd_t >= 1.0:
            released["t"] = t
            for rec in (rec_a, rec_b):
                rec.falls = []
            twip_obs.sensor_sync_reset(base, None)
            base.observation_manager.reset(torch.tensor([0], device=base.device))
            wrap_b["pos"] = None
            ros.reset_stack()
            if inproc is not None:
                inproc.reset()
            print(f"[dual] t={t:7.2f}s ROS policy running: released both robots")
    robot_b.set_joint_velocity_target_index(target=target, joint_ids=wid_b)
    robot_b.write_data_to_sim()
    rec_b.add("phys", {"t": t, **{k: v for k, v in tb.items()}, "wheel_pos_unwrapped": wheel_pos,
                       "imu_gyro": gyro, "imu_accel": accel})

    # ---- Isaac Lab robot: truth + its (sensor-sync) IMU sample
    ta = truth(robot_a, wid_a)
    rec_a.add("phys", {"t": t, **ta})

    # ---- falls: respawn upright after > 40 deg for 1 s
    for key, robot, wid, tr, rec in () if released["t"] is None else (("a", robot_a, wid_a, ta, rec_a), ("b", robot_b, wid_b, tb, rec_b)):
        fall_steps[key] = fall_steps[key] + 1 if tr["tilt"] > 40.0 else 0
        if fall_steps[key] * base.physics_dt >= 1.0:
            fall_steps[key] = 0
            rec.falls.append(t)
            respawn(robot, wid)
            if key == "a":
                twip_obs.sensor_sync_reset(base, None)
                base.observation_manager.reset(torch.tensor([0], device=base.device))
            else:
                wrap_b["pos"] = None
                ros.reset_stack()
                if inproc is not None:
                    inproc.reset()
            print(f"[dual] t={t:7.2f}s respawned the {'Isaac Lab' if key == 'a' else 'ROS'} robot")


base.scene.update = on_physics_step

# ------------------------------------------------------------------ main loop (control steps of the Isaac Lab robot)
os.makedirs(args.out, exist_ok=True)
run = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
wall0, sim0 = time.monotonic(), 0.0
obs, _ = env.reset()

# Isaac Sim's own SIGINT handler shuts the app down at once (the save below would never run):
# replace it with one that only asks the loop to stop.
import signal  # noqa: E402

stop = {"requested": False}


def _request_stop(signum, frame):
    if stop["requested"]:
        raise KeyboardInterrupt  # second Ctrl-C: give up waiting
    stop["requested"] = True
    print("\n[dual] Ctrl-C: stopping and saving the recordings (Ctrl-C again to abort)...", flush=True)


signal.signal(signal.SIGINT, _request_stop)
paths = {"a": os.path.join(args.out, f"{run}_isaaclab.npz"), "b": os.path.join(args.out, f"{run}_ros.npz")}
next_autosave = args.autosave
sync = twip_obs.get_sensor_sync(base)
print(f"[dual] Isaac Lab robot at the env origin, ROS robot at y=+{args.spacing} m. Waiting for the ROS stack "
      f"(bringup start_sim:=false). Ctrl-C to stop and save to {args.out}/{run}_*.npz")
try:
    while True:  # until --duration or Ctrl-C (app.is_running() is False headless before the first step)
        cmd_lin, cmd_ang = ros.cmd
        term = base.command_manager.get_term("base_velocity")
        term.vel_command_b[:, 0] = 0.0
        term.vel_command_b[:, 1] = cmd_lin
        term.vel_command_b[:, 2] = cmd_ang
        o = obs["policy"][0].cpu().numpy()
        action = policy.act(o)
        g = sync.kf.projected_gravity()[0].cpu().numpy()
        rec_a.add("ctrl", {"t": sim_step * dt, "command": [0.0, cmd_lin, cmd_ang], "obs": o,
                           "action": action, "est_gravity": g, "est_lean": math.degrees(math.atan2(g[1], -g[2])),
                           "est_v_y": float(sync.lin_vel[0, 0])})
        obs, *_ = env.step(torch.tensor(action, device=base.device, dtype=torch.float32).unsqueeze(0))
        if args.realtime and not args.pace_per_step:
            ahead = (sim_step * dt - sim0) - (time.monotonic() - wall0)
            if ahead > 0:
                time.sleep(ahead)
        if args.duration and sim_step * dt >= args.duration:
            break
        if stop["requested"]:
            break
        if args.autosave and sim_step * dt >= next_autosave:
            rec_a.save(paths["a"])
            rec_b.save(paths["b"])
            next_autosave += args.autosave
except KeyboardInterrupt:
    pass
except Exception:
    import traceback

    traceback.print_exc()  # app.close() below exits the process before an uncaught exception is printed
    sys.stdout.flush()
    sys.stderr.flush()
finally:
    pa = rec_a.save(paths["a"])
    pb = rec_b.save(paths["b"])
    print(f"[dual] saved {pa} ({len(rec_a.phys)} physics steps) and {pb} ({len(rec_b.ctrl)} /body_states, "
          f"{len(rec_b.streams.get('cmd', []))} /joint_commands)")
    ros.destroy_node()
    rclpy.try_shutdown()
    env.close()
    app.close()
