# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to play a checkpoint of an RL agent from skrl, driven by ROS 2 velocity commands
(same as play_teleop.py) while ALSO publishing what Nav2 + SLAM Toolbox need to navigate:
an RTX lidar's ``sensor_msgs/LaserScan`` on ``/scan`` (a 2D NVIDIA RTX lidar config, e.g.
Example_Rotary_2D) and the wheel+IMU-Kalman-filtered ``nav_msgs/Odometry`` + ``odom ->
base_link`` TF on ``/odom`` (see ``Twip.utils.ros_odom.OdomPublisher``). Pair with the
``twip`` ROS 2 package's ``launch/nav_bringup.launch.py``.

Must be run with --num_envs 1: the RTX lidar/render-product pipeline and the world-frame
dead-reckoning odometry are only meaningful for a single, real-time robot instance.

Visit the skrl documentation (https://skrl.readthedocs.io) to see the examples structured in
a more user-friendly way.
"""

import argparse
import contextlib
import os
import random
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
from Twip.tasks.manager_based.twip.mdp.observations import find_lin_vel_estimator
from Twip.utils.ros_odom import OdomPublisher
from Twip.utils.ros_teleop import TeleopVelocityCommand
from Twip.utils.velocity_plot import VelocityPlot

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

SKRL_VERSION = "2.1.0"

# -- argparse ----------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Play a checkpoint of an RL agent from skrl, publishing lidar+odometry for Nav2."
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
    "--plot",
    action="store_true",
    default=False,
    help="Live-plot commanded vs. estimated vs. ground-truth body velocity for environment 0 during play.",
)
parser.add_argument(
    "--plot_hz", type=float, default=5.0, help="Redraw rate of the --plot window [Hz] (samples are recorded every step)."
)
parser.add_argument(
    "--teleop_topic",
    type=str,
    default="/cmd_vel",
    help="ROS 2 geometry_msgs/Twist topic to read velocity commands from.",
)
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
        " navigation environment (walls/obstacles) to spawn as a scene asset."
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
# `/scan` shows up as a topic with a registered publisher, yet never publishes a single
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
    """Attach a background environment (walls/obstacles for SLAM/Nav2 to see) as a scene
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
    """Create an RTX lidar under the robot's `imu_link` prim (the v2 robot has no lidar_link) and attach a ROS 2
    LaserScan writer to it, mirroring
    IsaacSim/standalone_examples/api/isaacsim.ros2.bridge/rtx_lidar.py exactly (including its
    ``_read_laser_scan_metadata`` pattern -- the scan geometry is read off the prim rather
    than hand-typed, so it always matches whatever the config asset actually authors).

    Called *before* ``env.reset()`` and marks ``/isaaclab/render/rtx_sensors`` so
    ``ManagerBasedEnv``'s own "wait for RTX textures to warm up" logic (normally reserved for
    IsaacLab's own Camera/RTX sensor classes, which this bypasses -- IsaacLab has no native
    RTX-lidar scene-cfg class) also applies to this sensor on the first reset.
    """
    import omni.replicator.core as rep
    from isaacsim.sensors.experimental.rtx import Lidar

    robot_prim_path = f"{base_env.scene.env_prim_paths[0]}/Robot"
    # The v2 robot has no lidar_link: the lidar is mounted on imu_link (base_link axes).
    lidar_path = f"{robot_prim_path}/Geometry/base_link/body_link/imu_link/RtxLidar"

    # Create an RTX Lidar with FULL auxiliary output level so the GenericModelOutput buffer carries
    # every per-point metadata field (intensity, object ID, hit normal, ...). This sets
    # ``_replicator:rendervar:GenericModelOutput:channels = ["FULL"]`` on the OmniLidar prim.
    lidar = Lidar.create(
        path=lidar_path,
        config="Example_Rotary",
        tick_rate=10.0,
        aux_output_level="FULL",
        translations=[[0.0, 0.0, 0.0]],
    )

    # RTX sensors must be assigned to their own render product.
    hydra_texture = rep.create.render_product(lidar.paths[0], [1, 1], name="Isaac")

    # Attach the RTX-Lidar PointCloud2 writer directly. The ``output*`` flags select which
    # auxiliary fields are unpacked from the GMO buffer and written into the PointCloud2 message.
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

    # Keep every object with a role in the render/write pipeline referenced by the caller.
    # Nothing here uses LidarSensor (which would hold these itself) -- these are plain local
    # variables, so once this function returns, an unreferenced render product/writer doesn't
    # vanish *immediately* (Python's GC doesn't reclaim cyclic/C-extension-held references the
    # instant they go out of scope), but it does eventually get swept on some later GC cycle,
    # silently killing the pipeline with no error a short while after startup. The caller must
    # keep this tuple alive for as long as the lidar should keep publishing.
    return lidar, hydra_texture, writer, object_id_map_writer


def main():
    """Play with skrl agent, publishing lidar + odometry for Nav2 / SLAM Toolbox."""
    env_cfg, experiment_cfg = resolve_task_config(args_cli.task, agent_cfg_entry_point)
    with launch_simulation(env_cfg, args_cli):
        # enable the ROS 2 bridge extension before TeleopVelocityCommand/OdomPublisher import
        # rclpy, and before the RTX lidar's ROS2 LaserScan writer is attached -- both require a
        # live SimulationApp and the writer names to already be registered.
        # Isaac Lab 3.0's Kit experience doesn't preload isaacsim.core.experimental.*, so enable the
        # extensions through Kit's own extension manager.
        import omni.kit.app

        _ext_manager = omni.kit.app.get_app().get_extension_manager()
        for _ext in ("isaacsim.ros2.bridge", "isaacsim.sensors.experimental.rtx"):
            _ext_manager.set_extension_enabled_immediate(_ext, True)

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

        if env_cfg.scene.num_envs != 1:
            print(
                f"[WARNING] --num_envs={env_cfg.scene.num_envs}: the RTX lidar and odometry publisher only"
                " drive/read environment 0. Use --num_envs 1 for a real navigation run."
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

        # background environment (walls/obstacles) for the lidar to see and SLAM/Nav2 to map --
        # attached to the scene cfg *before* gym.make() so it's spawned as part of normal scene
        # construction, not an ad-hoc post-hoc stage reference.
        _add_environment_to_scene(env_cfg, args_cli.environment_usd)

        # create isaac environment
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

        # keep a handle to the base ManagerBasedRLEnv (before any further wrapping) so the
        # velocity plot, ROS 2 teleop bridge, RTX lidar, and odometry publisher can read/write
        # the scene and managers directly, independent of whichever wrappers (video, skrl) get
        # stacked on top below.
        base_env = env.unwrapped


        # RTX lidar -> /point_cloud. Created here, right after the scene exists but *before* the
        # checkpoint loads and env.reset() runs, so IsaacLab's RTX texture warm-up (now that
        # /isaaclab/render/rtx_sensors is set, see _attach_lidar) actually covers it.
        # `lidar_handles` must stay referenced for the whole run -- see _attach_lidar's
        # docstring: an unreferenced render product/writer gets garbage-collected eventually
        # (not immediately), silently killing the lidar a while after startup.
        lidar_handles = _attach_lidar(base_env, args_cli.lidar_config)
        print(f"[INFO] RTX lidar ({args_cli.lidar_config}) publishing PointCloud2 on /point_cloud")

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

        # ROS 2 teleop bridge -- subscribes to args_cli.teleop_topic and overrides the
        # base_velocity command each step (see TeleopVelocityCommand for the axis convention).
        teleop = TeleopVelocityCommand(topic=args_cli.teleop_topic)
        print(f"[INFO] Teleop bridge listening on: {args_cli.teleop_topic}")

        # wheel+IMU Kalman odometry -> /odom + TF
        odom_pub = OdomPublisher()
        print("[INFO] Odometry publishing on /odom")

        def _publish_odom():
            estimator = find_lin_vel_estimator(base_env)
            if estimator is None:
                return  # observation term hasn't run yet (e.g. before the first env.reset())
            odom_pub.publish(
                estimator.lin_vel[0, 0].item(),
                base_env.scene["pva"].data.quat_w.torch[:1],
                base_env.scene["imu"].data.ang_vel_b.torch[0, 2].item(),
                base_env.step_dt,
            )

        # reset environment
        obs, _ = env.reset()
        teleop.apply(base_env)
        _publish_odom()
        states = env.state()
        timestep = 0

        # optional live plot of commanded vs. estimated vs. ground-truth body velocity (env 0)
        vel_plot = VelocityPlot(base_env, redraw_hz=args_cli.plot_hz) if args_cli.plot else None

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
                    _publish_odom()
                    states = env.state()
                if vel_plot is not None:
                    vel_plot.update()
                if args_cli.video:
                    timestep += 1
                    if timestep == args_cli.video_length:
                        break

                sleep_time = dt - (time.time() - start_time)
                if args_cli.real_time and sleep_time > 0:
                    time.sleep(sleep_time)

            # close the simulator
            if vel_plot is not None:
                vel_plot.close()
            teleop.close()
            odom_pub.close()
            env.close()
        except KeyboardInterrupt:
            if vel_plot is not None:
                vel_plot.close()
            teleop.close()
            odom_pub.close()


if __name__ == "__main__":
    main()
