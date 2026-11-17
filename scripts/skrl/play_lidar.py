# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to play a checkpoint of an RL agent from skrl -- just to keep the self-balancing Twip
upright -- while attaching an RTX lidar (an NVIDIA RTX lidar config, e.g. Example_Rotary_2D)
under the robot's ``imu_link`` prim (the v2 robot has no lidar_link) and publishing its ``sensor_msgs/PointCloud2`` on
``/point_cloud`` over ROS 2, so it can be eyeballed in rviz2 (set rviz2's Fixed Frame to
``imu_link`` directly; no odom/TF is published here, so there's no other frame to pick).

Always drives the robot from ``/cmd_vel`` (a ``geometry_msgs/Twist``), exactly like
``play_teleop.py`` -- ``Twip.utils.ros_teleop.TeleopVelocityCommand`` subscribes
unconditionally and overrides the command each step, so anything publishing that topic (a
hand-run ``ros2 topic pub``, ``joystick.launch.py`` in another terminal, ...) drives the robot.
Optionally (``--teleop``), this script can also start that publisher itself: the ``joy_node``
+ ``teleop_twist_joy`` pair (mirroring the ``twip`` ROS 2 package's ``joystick.launch.py``,
with an interactive prompt to pick which physical gamepad if more than one is plugged in) or
``teleop_twist_keyboard``. No odometry or Nav2 bridging -- see ``play_nav.py`` for that.

Must be run with --num_envs 1: the RTX lidar/render-product pipeline is only meaningful for a
single, real-time robot instance.

Visit the skrl documentation (https://skrl.readthedocs.io) to see the examples structured in
a more user-friendly way.
"""

import argparse
import contextlib
import os
import random
import subprocess
import sys
import time

import gymnasium as gym
import skrl
import torch
from packaging import version

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.utils.dict import print_dict

from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import (
    get_checkpoint_path,
    resolve_task_config,
    setup_preset_cli,
)

import Twip.tasks  # noqa: F401
from Twip.utils.ros_teleop import TeleopVelocityCommand

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

SKRL_VERSION = "2.1.0"

# -- argparse ----------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Play a checkpoint of an RL agent from skrl, publishing an RTX lidar scan for rviz2."
)
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent",
    type=str,
    default=None,
    help=(
        "Name of the RL agent configuration entry point. Defaults to None, in which case the argument "
        "--algorithm is used to determine the default agent configuration entry point."
    ),
)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax"],
    help="The ML framework used for training the skrl agent.",
)
parser.add_argument(
    "--algorithm",
    type=str,
    default="PPO",
    choices=["AMP", "PPO", "IPPO", "MAPPO"],
    help="The RL algorithm used for training the skrl agent.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--lidar_config",
    type=str,
    default="Example_Rotary_2D",
    help=(
        "RTX lidar sensor config name (from isaacsim.sensors.experimental.rtx's"
        " SUPPORTED_LIDAR_CONFIGS) -- NVIDIA's Example_Rotary_2D is a 2D scan config."
    ),
)
parser.add_argument(
    "--environment_usd",
    type=str,
    default="/Environments/Simple_Warehouse/full_warehouse.usd",
    help=(
        "USD path (relative to isaaclab.utils.assets.ISAAC_NUCLEUS_DIR) for the background"
        " environment (walls/obstacles) to spawn as a scene asset, so the lidar has something"
        " to scan. Pass an empty string to skip it and use the bare ground plane."
    ),
)
parser.add_argument(
    "--teleop",
    type=str,
    default="none",
    choices=["none", "joystick", "keyboard"],
    help=(
        "Optionally have this script itself start a /cmd_vel publisher: 'joystick' starts"
        " joy_node + teleop_twist_joy (prompting to pick a gamepad if more than one is"
        " connected, unless --joy_device_id is given); 'keyboard' starts teleop_twist_keyboard"
        " in this terminal; 'none' (default) starts nothing -- the script still always listens"
        " on --teleop_topic, so run joystick.launch.py (or anything else publishing Twist) in"
        " another terminal instead if you'd rather not have this script manage that process."
    ),
)
parser.add_argument(
    "--joy_device_id",
    type=int,
    default=None,
    help="joy_node 'device_id' (SDL joystick index) to use for --teleop joystick. Skips the interactive prompt.",
)
parser.add_argument(
    "--gamepad",
    type=str,
    default="ps4",
    choices=["ps4", "xbox"],
    help="Gamepad mapping for --teleop joystick: the twip package's config/teleop/joystick_<gamepad>.yaml.",
)
parser.add_argument(
    "--teleop_topic",
    type=str,
    default="/cmd_vel",
    help="ROS 2 geometry_msgs/Twist topic to drive the robot from (always subscribed, regardless of --teleop).",
)
parser.add_argument(
    "--absolute_twist",
    action="store_true",
    default=False,
    help=(
        "Use the Twist's linear.x / angular.z as m/s and rad/s as given. By default they are stick deflections in"
        " [-1, 1], scaled onto the env's command ranges (lin_vel_x, ang_vel_z)."
    ),
)
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)

if args_cli.video:
    args_cli.enable_cameras = True

# The RTX lidar needs the RTX render pipeline actually running -- AppLauncher gates all
# rendering extensions behind `not headless or livestream or enable_cameras or xr` (see
# isaaclab.app.app_launcher.AppLauncher._rendering_enabled) since they add startup/sim cost
# when not needed. Without this, the lidar's ROS2 writer is created but never actually fires:
# `/point_cloud` shows up as a topic with a registered publisher, yet never publishes a single
# message, with no error anywhere. Force it on unconditionally since (unlike --video) this
# script always needs a working RTX lidar, not just optionally.
args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

# -- check skrl version ------------------------------------------------------
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_VERSION}'"
    )
    exit()

# config shortcuts
if args_cli.agent is None:
    algorithm = args_cli.algorithm.lower()
    agent_cfg_entry_point = "skrl_cfg_entry_point" if algorithm in ["ppo"] else f"skrl_{algorithm}_cfg_entry_point"
else:
    agent_cfg_entry_point = args_cli.agent
    algorithm = agent_cfg_entry_point.split("_cfg")[0].split("skrl_")[-1].lower()


def _add_environment_to_scene(env_cfg, usd_path: str):
    """Attach a background environment (walls/obstacles for the lidar to see) as a scene
    asset, so it's spawned as part of normal IsaacLab scene construction inside ``gym.make()``
    instead of via an ad-hoc post-hoc stage reference. Must be called *before* ``gym.make()``.

    ``InteractiveScene`` discovers ``AssetBaseCfg``-typed attributes on the scene cfg
    dynamically (not from a fixed field list), so this doesn't require a dedicated
    navigation-specific ``SceneCfg`` subclass -- attaching one extra attribute is enough.

    Note: TwipSceneCfg (twip_env_cfg.py) already spawns its own analytic ground plane at
    /World/ground -- shared with training, so left as-is rather than risking a change to the
    contact surface the policy was tuned against. The warehouse asset brings its own floor
    mesh too, so the two floors end up physically overlapping near z=0; harmless for a robot
    resting on top of both (same effect as one floor), just a minor redundancy.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

    env_cfg.scene.warehouse = AssetBaseCfg(
        prim_path="/World/Environment",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}{usd_path}"),
    )


def _attach_lidar(base_env, config: str):
    """Create an RTX lidar under the robot's `imu_link` prim (the v2 robot has no lidar_link) and attach ROS 2
    PointCloud2 + object-ID-map writers to it directly via Replicator, plus an in-viewport
    debug-draw writer so the point cloud is visible in Isaac Sim itself without ROS2/rviz2.
    The ROS2 side is ported verbatim from play_nav.py's ``_attach_lidar`` (same
    config/tick_rate/translations/frameId/writer setup) so the raw lidar output can be
    debugged here in isolation, without play_nav.py's odometry/teleop/Nav2 plumbing running
    every step in the loop alongside it.

    Called *before* ``env.reset()``.
    """
    import omni.replicator.core as rep
    from isaacsim.sensors.experimental.rtx import Lidar

    robot_prim_path = f"{base_env.scene.env_prim_paths[0]}/Robot"
    # The v2 robot has no lidar_link: the lidar is mounted on imu_link (base_link axes).
    lidar_path = f"{robot_prim_path}/Geometry/base_link/body_link/imu_link/RtxLidar"

    # Create an RTX Lidar with FULL auxiliary output level
    lidar = Lidar.create(
        path=lidar_path,
        config=config,
        tick_rate=10.0,
        aux_output_level="FULL",
        translations=[[0.0, 0.0, 0.0]],
    )

    # RTX sensors must be assigned to their own render product.
    hydra_texture = rep.create.render_product(lidar.paths[0], [1, 1], name="Isaac")

    # Attach the RTX-Lidar PointCloud2 writer directly. 
    writer = rep.writers.get("RtxLidarROS2PublishPointCloud")
    writer.initialize(
        topicName="point_cloud",
        frameId="imu_link",
        outputIntensity=True,
        outputObjectId=True,
    )
    writer.attach([hydra_texture])

    # Publish the Object-ID-to-prim-path map on a separate topic so subscribers can resolve
    # returns back to USD prims.
    object_id_map_writer = rep.writers.get("ROS2PublishObjectIdMap")
    object_id_map_writer.initialize(topicName="object_id_map")
    object_id_map_writer.attach([hydra_texture])

    # Draw the point cloud live in the Isaac Sim viewport itself
    draw_writer = rep.writers.get("RtxSensorDebugDrawPointCloud")
    draw_writer.initialize(color=[0.0, 1.0, 0.5, 1.0], size=0.01)
    draw_writer.attach([hydra_texture])

    return lidar, hydra_texture, writer, object_id_map_writer, draw_writer


def _joy_package_share_dir() -> str:
    """Resolve the ``twip`` ROS 2 package's share directory (holds ``config/teleop/joystick_<gamepad>.yaml``)
    via ``ros2 pkg prefix`` rather than importing ``ament_index_python`` directly -- this
    script runs under the IsaacLab/Isaac Sim Python interpreter, a different one than the
    system ROS 2 install, so ament_index_python isn't guaranteed importable in-process, but the
    ``ros2`` CLI is (it must already be on PATH for isaacsim.ros2.bridge/rclpy to work at all).
    """
    try:
        prefix = subprocess.check_output(["ros2", "pkg", "prefix", "twip"], text=True).strip()
    except subprocess.CalledProcessError:
        raise SystemExit(
            "[ERROR] ROS 2 package 'twip' not found: source the TWIP-ROS2 workspace first"
            " (source ~/ros2_ws/install/setup.bash), or use --teleop none and run joystick.launch.py separately."
        )
    return os.path.join(prefix, "share", "twip")


def _list_joystick_devices() -> list[tuple[int, str]]:
    """Parse ``ros2 run joy joy_enumerate_devices``'s table into (device_id, name) pairs --
    ``device_id`` is exactly the SDL joystick index ``joy_node``'s ``device_id`` param expects.
    """
    output = subprocess.check_output(["ros2", "run", "joy", "joy_enumerate_devices"], text=True, timeout=10)
    devices = []
    for line in output.splitlines():
        parts = [p.strip() for p in line.split(":")]
        if len(parts) >= 5 and parts[0].isdigit():
            devices.append((int(parts[0]), parts[-1]))
    return devices


def _select_joystick_device(requested_id: int | None) -> int:
    """Pick which physical gamepad ``joy_node`` should open, prompting interactively when more
    than one is plugged in and ``--joy_device_id`` wasn't given.
    """
    if requested_id is not None:
        return requested_id

    try:
        devices = _list_joystick_devices()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        print(f"[WARNING] Could not enumerate joystick devices ({exc}); defaulting to device_id=0.")
        return 0

    if not devices:
        print("[WARNING] No joystick devices detected; defaulting to device_id=0.")
        return 0
    if len(devices) == 1:
        device_id, name = devices[0]
        print(f"[INFO] Using the only detected gamepad: [{device_id}] {name}")
        return device_id

    print("[INFO] Multiple gamepads detected:")
    for device_id, name in devices:
        print(f"  [{device_id}] {name}")
    valid_ids = {device_id for device_id, _ in devices}
    while True:
        choice = input(f"Select a gamepad device_id ({', '.join(str(d) for d in sorted(valid_ids))}): ").strip()
        if choice.isdigit() and int(choice) in valid_ids:
            return int(choice)
        print("[WARNING] Invalid selection, try again.")


def _start_teleop(mode: str, joy_device_id: int | None, gamepad: str = "ps4") -> list[subprocess.Popen]:
    """Launch the requested teleop input pipeline as ROS 2 node subprocesses, publishing
    ``geometry_msgs/Twist`` on ``/cmd_vel`` for ``TeleopVelocityCommand`` to read. Mirrors the
    ``twip`` ROS 2 package's ``joystick.launch.py`` (joy_node + teleop_twist_joy) for
    'joystick', run directly here (instead of via a separate ``ros2 launch``) so a physical
    gamepad can be picked interactively first.
    """
    if mode == "none":
        return []

    if mode == "joystick":
        joy_params = os.path.join(_joy_package_share_dir(), "config", "teleop", f"joystick_{gamepad}.yaml")
        device_id = _select_joystick_device(joy_device_id)
        print(f"[INFO] Starting joy_node (device_id={device_id}) + teleop_twist_joy -> /cmd_vel")
        print(f"[INFO] Hold the enable button (see {joy_params}'s enable_button) while moving the stick.")
        return [
            subprocess.Popen([
                "ros2", "run", "joy", "joy_node",
                "--ros-args", "--params-file", joy_params, "-p", f"device_id:={device_id}",
            ]),
            subprocess.Popen([
                "ros2", "run", "teleop_twist_joy", "teleop_node",
                "--ros-args", "--params-file", joy_params,
            ]),
        ]

    if mode == "keyboard":
        print("[INFO] Starting teleop_twist_keyboard -> /cmd_vel")
        print("[INFO] Keep this terminal focused -- Isaac Sim log lines will interleave with its on-screen keys.")
        # Inherits this process's stdin/stdout so it can read keypresses from and print its key
        # legend to this same terminal -- it uses termios directly, not a rclpy subscription,
        # so it can't be driven any other way.
        return [subprocess.Popen(["ros2", "run", "teleop_twist_keyboard", "teleop_twist_keyboard"])]

    raise ValueError(f"Unknown --teleop mode: {mode}")


def _stop_teleop(procs: list[subprocess.Popen]) -> None:
    for proc in procs:
        proc.terminate()
    for proc in procs:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    """Play with skrl agent (to stay balanced), publishing an RTX lidar scan for rviz2."""
    env_cfg, experiment_cfg = resolve_task_config(args_cli.task, agent_cfg_entry_point)
    with launch_simulation(env_cfg, args_cli):
        # enable the ROS 2 bridge extension before the RTX lidar's ROS2 PointCloud2 writer is
        # attached -- it requires a live SimulationApp and the writer names to already be
        # registered.
        # Isaac Lab 3.0's Kit experience doesn't preload isaacsim.core.experimental.*, so enable the
        # extensions through Kit's own extension manager.
        import omni.kit.app

        _ext_manager = omni.kit.app.get_app().get_extension_manager()
        for _ext in ("isaacsim.ros2.bridge", "isaacsim.sensors.experimental.rtx"):
            _ext_manager.set_extension_enabled_immediate(_ext, True)

        # Prevent isaacsim.core.throttling from silently killing the lidar writer after the
        # first timeline stop/pause (e.g. env.reset()). That extension's _on_stop/_on_pause
        # handlers start a delayed timer that re-enables /app/asyncRendering unless Replicator
        # is judged to "own" the setting -- but that check
        # (_is_replicator_managing_async_rendering, gated on AnnotatorRegistry.has_attached_
        # annotators() or the orchestrator's run status) never sees our raw
        # rep.writers.get(...)/writer.attach(...) pipeline, since we drive rendering through
        # IsaacLab's own env.step() rather than the Replicator orchestrator and never register
        # an explicit annotator. So the extension "wins" and flips async rendering back on the
        # first time the timeline stops -- which causes Replicator to start silently skipping
        # scheduled frames for any writer, including ours. Setting this False (verified in
        # isaacsim.core.throttling's extension.py: every _on_stop/_on_pause/_on_frame_update
        # re-enable path is gated on this exact setting) stops that timer from ever starting,
        # regardless of whether Replicator "owns" anything.
        import carb

        carb.settings.get_settings().set_bool("/exts/isaacsim.core.throttling/enable_async", False)

        # Tell IsaacLab this run has an RTX sensor, even though our lidar bypasses IsaacLab's own
        # Camera class entirely (IsaacLab has no native RTX-lidar sensor type). ManagerBasedEnv /
        # ManagerBasedRLEnv gate their reset-time RTX catch-up rendering (extra sim.render() calls
        # after a reset, and waiting for RTX assets to finish loading) on self.has_rtx_sensors,
        # which is read from this exact setting once during gym.make() and cached for the life of
        # the env (isaaclab.envs.manager_based_env.ManagerBasedEnv.__init__). IsaacLab's own Camera
        # class sets this same flag during its own __init__ for the same reason (see
        # isaaclab.sensors.camera.camera.Camera.__init__: "must be set pre-sim.reset() because
        # SimulationContext.is_rendering and several env classes read it before the renderer's
        # __init__ runs"). Without it, every reset -- including the automatic per-environment reset
        # ManagerBasedRLEnv.step() runs when an episode terminates (e.g. this self-balancing Twip
        # falling over well before its 20s episode_length_s cap) -- teleports the robot with no
        # compensating re-render, and the RTX lidar's render product/writer pipeline never
        # recovers: it streams a handful of messages, then goes silent. Must be set before
        # gym.make() below -- setting it later (e.g. in _attach_lidar(), which only runs after the
        # env already exists) is too late, since has_rtx_sensors has already been cached by then.
        from isaaclab.app import get_settings_manager

        get_settings_manager().set("/isaaclab/render/rtx_sensors", True)

        if args_cli.ml_framework.startswith("torch"):
            from skrl.utils.runner.torch import Runner
        elif args_cli.ml_framework.startswith("jax"):
            from skrl.utils.runner.jax import Runner

        from isaaclab_rl.skrl import SkrlVecEnvWrapper

        # grab task name for checkpoint path
        task_name = args_cli.task.split(":")[-1]
        train_task_name = task_name.replace("-Play", "")

        # override configurations with non-hydra CLI arguments
        env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

        # Even with has_rtx_sensors marked True above, IsaacLab's default num_rerenders_on_reset
        # is 0 (ManagerBasedEnvCfg.num_rerenders_on_reset), which skips the reset-time re-render
        # loops entirely (both the one-off env.reset() and every automatic per-episode reset in
        # ManagerBasedRLEnv.step()). A couple of extra render passes after each reset is what
        # actually lets the RTX lidar's render product catch up to the teleported robot pose.
        env_cfg.num_rerenders_on_reset = 2

        if env_cfg.scene.num_envs != 1:
            print(
                f"[WARNING] --num_envs={env_cfg.scene.num_envs}: the RTX lidar only drives/reads"
                " environment 0. Use --num_envs 1 for a clean single-robot lidar test."
            )

        # configure the ML framework into the global skrl variable
        if args_cli.ml_framework.startswith("jax"):
            skrl.config.jax.backend = "jax" if args_cli.ml_framework == "jax" else "numpy"

        # randomly sample a seed if seed = -1
        if args_cli.seed == -1:
            args_cli.seed = random.randint(0, 10000)

        # set the agent and environment seed from command line
        experiment_cfg["seed"] = args_cli.seed if args_cli.seed is not None else experiment_cfg["seed"]
        env_cfg.seed = experiment_cfg["seed"]

        # specify directory for logging experiments (load checkpoint)
        log_root_path = os.path.join("logs", "skrl", experiment_cfg["agent"]["experiment"]["directory"])
        log_root_path = os.path.abspath(log_root_path)
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        # get checkpoint path
        if args_cli.use_pretrained_checkpoint:
            resume_path = get_published_pretrained_checkpoint("skrl", train_task_name)
            if not resume_path:
                print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
                return
        elif args_cli.checkpoint:
            resume_path = os.path.abspath(args_cli.checkpoint)
        else:
            resume_path = get_checkpoint_path(
                log_root_path, run_dir=f".*_{algorithm}_{args_cli.ml_framework}", other_dirs=["checkpoints"]
            )
        log_dir = os.path.dirname(os.path.dirname(resume_path))

        # set the log directory for the environment
        env_cfg.log_dir = log_dir

        # background environment (walls/obstacles) for the lidar to see -- attached to the
        # scene cfg *before* gym.make() so it's spawned as part of normal scene construction,
        # not an ad-hoc post-hoc stage reference.
        if args_cli.environment_usd:
            _add_environment_to_scene(env_cfg, args_cli.environment_usd)

        # create isaac environment
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

        # keep a handle to the base ManagerBasedRLEnv (before any further wrapping) so the
        # RTX lidar can be attached to the scene directly, independent of whichever wrappers
        # (video, skrl) get stacked on top below.
        base_env = env.unwrapped

        # RTX lidar -> /point_cloud
        lidar_handles = _attach_lidar(base_env, args_cli.lidar_config)
        print(f"[INFO] RTX lidar ({args_cli.lidar_config}) publishing PointCloud2 on /point_cloud")
        print("[INFO] In rviz2: set Fixed Frame to 'imu_link' and add a PointCloud2 display on /point_cloud.")

        # convert to single-agent instance if required by the RL algorithm
        if isinstance(env.unwrapped.cfg, DirectMARLEnvCfg) and algorithm in ["ppo"]:
            from isaaclab.envs import multi_agent_to_single_agent

            env = multi_agent_to_single_agent(env)

        # get environment (step) dt for real-time evaluation
        try:
            dt = env.step_dt
        except AttributeError:
            dt = env.unwrapped.step_dt

        # wrap for video recording
        if args_cli.video:
            video_kwargs = {
                "video_folder": os.path.join(log_dir, "videos", "play"),
                "step_trigger": lambda step: step == 0,
                "video_length": args_cli.video_length,
                "disable_logger": True,
            }
            print("[INFO] Recording videos during play.")
            print_dict(video_kwargs, nesting=4)
            env = gym.wrappers.RecordVideo(env, **video_kwargs)

        # wrap around environment for skrl
        env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)

        # configure and instantiate the skrl runner
        experiment_cfg["trainer"]["close_environment_at_exit"] = False
        experiment_cfg["agent"]["experiment"]["write_interval"] = 0
        experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
        runner = Runner(env, experiment_cfg)

        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        runner.agent.load(resume_path)
        runner.agent.enable_training_mode(False, apply_to_models=True)

        # optional: have this script start the requested input pipeline's ROS 2 node(s)
        # (joy_node+teleop_twist_joy, or teleop_twist_keyboard) publishing /cmd_vel itself,
        # instead of running joystick.launch.py (or anything else) in another terminal.
        teleop_procs = _start_teleop(args_cli.teleop, args_cli.joy_device_id, args_cli.gamepad)

        # ROS 2 teleop bridge -- always listens on args_cli.teleop_topic and overrides the
        # base_velocity command each step, exactly like play_teleop.py, regardless of whether
        # this script or something else is publishing that topic.
        teleop = TeleopVelocityCommand(topic=args_cli.teleop_topic, normalized=not args_cli.absolute_twist)
        mode = "absolute m/s, rad/s" if args_cli.absolute_twist else "normalized [-1, 1] -> command ranges"
        print(f"[INFO] Teleop bridge listening on: {args_cli.teleop_topic} ({mode})")

        # reset environment
        obs, _ = env.reset()
        teleop.apply(base_env)
        states = env.state()
        timestep = 0

        # simulate environment
        try:
            while True:
                start_time = time.time()

                with torch.inference_mode():
                    outputs = runner.agent.act(obs, states, timestep=0, timesteps=0)
                    if hasattr(env, "possible_agents"):
                        actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in env.possible_agents}
                    else:
                        actions = outputs[-1].get("mean_actions", outputs[0])
                    obs, _, _, _, _ = env.step(actions)
                    teleop.apply(base_env)
                    states = env.state()
                if args_cli.video:
                    timestep += 1
                    if timestep == args_cli.video_length:
                        break

                sleep_time = dt - (time.time() - start_time)
                if args_cli.real_time and sleep_time > 0:
                    time.sleep(sleep_time)

            # close the simulator
            teleop.close()
            _stop_teleop(teleop_procs)
            env.close()
        except KeyboardInterrupt:
            teleop.close()
            _stop_teleop(teleop_procs)


if __name__ == "__main__":
    main()
