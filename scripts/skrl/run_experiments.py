# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run a trained skrl checkpoint through fixed-command experiments and record the wheel actuators.

Each experiment: env reset (deterministic spawn) -> --settle s balancing at zero command (not
recorded) -> --duration s at the experiment's command, recorded every physics step (100 Hz).
Experiments (v_x [m/s], yaw rate [rad/s]):

    stationary  (0,    0)       balance only
    forward     (vx,   0)       pure forward
    yaw         (0,    wz)      pure yaw
    full        (vx,   wz)      full forward + yaw

vx / wz default to the max of the env's command ranges. Output, one CSV + JSON per experiment:

    <out>/<stamp>_isaaclab/<i>_<name>.csv   t, cmd_vx, cmd_wz, {left,right}_{pos,vel,acc,vel_target,effort},
                                           {left,right}_effort_model, action_{left,right}, body_vx, body_wz, tilt_deg
    <out>/<stamp>_isaaclab/<i>_<name>.json  command, timing, checkpoint, fall

effort is the PhysX measured joint force (projected joint forces): the same quantity Isaac Sim's
IsaacReadJointState publishes as /joint_states effort, so TWIP-ROS2's
twip_isaacsim_bridge/tools/actuator_experiments.py records comparable files. effort_model is Isaac
Lab's applied_torque: the implicit actuator's damping * (target - vel), clipped to the effort limit,
evaluated before the step. PhysX solves the drive implicitly, and the wheel (I ~ 3e-4 kg m^2) reaches
its target within a step, so effort_model overstates the real torque many times over: use effort.
acc is the 1-physics-step finite difference of the joint velocity.

    python scripts/skrl/run_experiments.py --task Twip-Locomotion-Play \\
        --checkpoint logs/skrl/twip/<run>/checkpoints/best_agent.pt [--experiments stationary,full]
"""

import argparse
import contextlib
import csv
import json
import math
import os
import sys
import time
from datetime import datetime

import gymnasium as gym
import skrl
import torch
from packaging import version

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path, resolve_task_config, setup_preset_cli

import Twip.tasks  # noqa: F401

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

SKRL_VERSION = "2.1.0"
WHEELS = ["left_wheel_joint", "right_wheel_joint"]
EXPERIMENTS = ("stationary", "forward", "yaw", "full")

# -- argparse ----------------------------------------------------------------
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="Twip-Locomotion-Play", help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (default: latest run).")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--ml_framework", type=str, default="torch", choices=["torch", "jax"])
parser.add_argument("--algorithm", type=str, default="PPO", choices=["AMP", "PPO", "IPPO", "MAPPO"])
parser.add_argument("--experiments", type=str, default=",".join(EXPERIMENTS),
                    help=f"comma-separated subset of {', '.join(EXPERIMENTS)}")
parser.add_argument("--vx", type=float, default=None, help="forward command [m/s] (default: max of the env's range)")
parser.add_argument("--wz", type=float, default=None, help="yaw-rate command [rad/s] (default: max of the env's range)")
parser.add_argument("--duration", type=float, default=10.0, help="recorded time per experiment [s]")
parser.add_argument("--settle", type=float, default=2.0, help="zero-command balancing before each recording [s]")
parser.add_argument("--out", type=str, default="logs/experiments", help="output directory")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(f"Unsupported skrl version: {skrl.__version__}. Install 'pip install skrl>={SKRL_VERSION}'")
    exit()

algorithm = args_cli.algorithm.lower()
agent_cfg_entry_point = "skrl_cfg_entry_point" if algorithm in ["ppo"] else f"skrl_{algorithm}_cfg_entry_point"


def configure(env_cfg):
    """One deterministic robot whose command only this script sets."""
    env_cfg.scene.num_envs = 1
    cmd = env_cfg.commands.base_velocity
    cmd.resampling_time_range = (1e9, 1e9)
    cmd.rel_standing_envs = 0.0
    if hasattr(cmd, "rel_heading_envs"):
        cmd.rel_heading_envs = 0.0
    events = env_cfg.events
    for name in ("physics_material", "randomize_body_mass", "randomize_wheel_mass", "randomize_body_inertia",
                 "randomize_body_com", "randomize_actuator_gains", "randomize_wheel_joint_params", "push_robot"):
        if getattr(events, name, None) is not None:
            setattr(events, name, None)
    events.reset_base.params["pose_range"] = {}
    events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    env_cfg.terminations.time_out = None
    env_cfg.curriculum = None


def write_experiment(folder, index, name, rows, meta):
    stem = os.path.join(folder, f"{index}_{name}")
    with open(f"{stem}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["t"])
        writer.writeheader()
        writer.writerows(rows)
    with open(f"{stem}.json", "w") as f:
        json.dump({**meta, "rows": len(rows)}, f, indent=2)
    return stem


def main():
    env_cfg, experiment_cfg = resolve_task_config(args_cli.task, agent_cfg_entry_point)
    with launch_simulation(env_cfg, args_cli):
        import warp as wp
        from isaaclab_rl.skrl import SkrlVecEnvWrapper
        from skrl.utils.runner.torch import Runner

        configure(env_cfg)
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
        experiment_cfg["seed"] = args_cli.seed if args_cli.seed is not None else experiment_cfg["seed"]
        env_cfg.seed = experiment_cfg["seed"]

        if args_cli.checkpoint:
            resume_path = os.path.abspath(args_cli.checkpoint)
        else:
            log_root_path = os.path.abspath(os.path.join("logs", "skrl", experiment_cfg["agent"]["experiment"]["directory"]))
            resume_path = get_checkpoint_path(log_root_path, run_dir=f".*_{algorithm}_{args_cli.ml_framework}",
                                              other_dirs=["checkpoints"])
        env_cfg.log_dir = os.path.dirname(os.path.dirname(resume_path))

        ranges = env_cfg.commands.base_velocity.ranges
        vx = args_cli.vx if args_cli.vx is not None else max(ranges.lin_vel_x)
        wz = args_cli.wz if args_cli.wz is not None else max(ranges.ang_vel_z)
        commands = {"stationary": (0.0, 0.0), "forward": (vx, 0.0), "yaw": (0.0, wz), "full": (vx, wz)}
        selected = [e.strip() for e in args_cli.experiments.split(",") if e.strip()]
        unknown = [e for e in selected if e not in commands]
        if unknown:
            raise SystemExit(f"Unknown experiments {unknown}; choose from {list(commands)}")

        env = gym.make(args_cli.task, cfg=env_cfg)
        base_env = env.unwrapped
        env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)

        experiment_cfg["trainer"]["close_environment_at_exit"] = False
        experiment_cfg["agent"]["experiment"]["write_interval"] = 0
        experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
        runner = Runner(env, experiment_cfg)
        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        runner.agent.load(resume_path)
        runner.agent.enable_training_mode(False, apply_to_models=True)

        robot = base_env.scene["robot"]
        wid, _ = robot.find_joints(WHEELS, preserve_order=True)
        term = base_env.command_manager.get_term("base_velocity")
        physics_dt, step_dt = base_env.physics_dt, base_env.step_dt

        # ---- per-physics-step recorder (the env calls scene.update once per substep)
        rec = {"on": False, "step": 0, "cmd": (0.0, 0.0), "action": torch.zeros(2), "rows": []}
        orig_update = base_env.scene.update

        def on_physics_step(dt):
            orig_update(dt)
            if not rec["on"]:
                return
            rec["step"] += 1
            d = robot.data
            pos = d.joint_pos.torch[0, wid].tolist()
            vel = d.joint_vel.torch[0, wid].tolist()
            acc = d.joint_acc.torch[0, wid].tolist()
            target = d.joint_vel_target.torch[0, wid].tolist()
            effort = wp.to_torch(robot.root_view.get_dof_projected_joint_forces())[0, wid].tolist()
            model = d.applied_torque.torch[0, wid].tolist()
            g = d.projected_gravity_b.torch[0]
            row = {"t": round(rec["step"] * physics_dt, 6), "cmd_vx": rec["cmd"][0], "cmd_wz": rec["cmd"][1]}
            for i, side in enumerate(("left", "right")):
                row.update({f"{side}_pos": pos[i], f"{side}_vel": vel[i], f"{side}_acc": acc[i],
                            f"{side}_vel_target": target[i], f"{side}_effort": effort[i]})
            for i, side in enumerate(("left", "right")):
                row[f"{side}_effort_model"] = model[i]
            row["action_left"], row["action_right"] = rec["action"].tolist()
            row["body_vx"] = float(d.root_link_lin_vel_b.torch[0, 0])
            row["body_wz"] = float(d.root_link_ang_vel_b.torch[0, 2])
            row["tilt_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))
            rec["rows"].append(row)

        base_env.scene.update = on_physics_step

        def step(obs, cmd):
            """One control step at command cmd; returns (obs, terminated)."""
            start = time.time()
            term.vel_command_b[:, 0] = cmd[0]
            term.vel_command_b[:, 1] = 0.0
            term.vel_command_b[:, 2] = cmd[1]
            with torch.inference_mode():
                outputs = runner.agent.act(obs, env.state(), timestep=0, timesteps=0)
                actions = outputs[-1].get("mean_actions", outputs[0])
                rec["action"] = actions[0].detach().cpu()
                obs, _, terminated, _, _ = env.step(actions)
            sleep_time = step_dt - (time.time() - start)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)
            return obs, bool(terminated.any())

        folder = os.path.join(args_cli.out, datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_isaaclab")
        os.makedirs(folder, exist_ok=True)
        n_settle, n_record = round(args_cli.settle / step_dt), round(args_cli.duration / step_dt)
        for index, name in enumerate(selected, start=1):
            cmd = commands[name]
            obs, _ = env.reset()
            rec.update(on=False, step=0, cmd=(0.0, 0.0), rows=[])
            fell_settling = False
            for _ in range(n_settle):
                obs, fell_settling = step(obs, (0.0, 0.0))
                if fell_settling:
                    break
            rec.update(on=True, cmd=cmd)
            fall_t = None
            if not fell_settling:
                for _ in range(n_record):
                    obs, fell = step(obs, cmd)
                    if fell:  # the env has already auto-reset: stop before the respawn pollutes the data
                        fall_t = rec["step"] * physics_dt
                        break
            rec["on"] = False
            meta = {"experiment": name, "source": "isaaclab", "cmd_vx": cmd[0], "cmd_wz": cmd[1],
                    "duration_s": args_cli.duration, "settle_s": args_cli.settle, "checkpoint": resume_path,
                    "task": args_cli.task, "physics_dt": physics_dt, "control_dt": step_dt,
                    "action_scale": float(env_cfg.actions.joint_velocity.scale),
                    "fell": fell_settling or fall_t is not None, "fall_t": 0.0 if fell_settling else fall_t}
            stem = write_experiment(folder, index, name, rec["rows"], meta)
            status = "FELL while settling" if fell_settling else (f"FELL at {fall_t:.2f}s" if fall_t else "ok")
            print(f"[experiment] {index}/{len(selected)} {name:<10} v_x={cmd[0]:+.2f} w_z={cmd[1]:+.2f}: "
                  f"{len(rec['rows'])} rows, {status} -> {stem}.csv")

        base_env.scene.update = orig_update
        env.close()


if __name__ == "__main__":
    main()
