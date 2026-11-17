"""Data-path timing of the Isaac Lab env, stage by stage (the training-time control loop).

Runs Twip-Locomotion-Play (1 env, free-running like training) with a checkpoint and records, for every
control step, CLOCK_MONOTONIC wall times of each stage of the loop:

    physics step end (last substep) -> scene/sensor update done (IMU, PVA, velocity filter)
    -> observation computed -> observation on the CPU -> policy inference done
    -> next env.step: action processed -> action applied -> physics step starts -> physics step ends

Saved as <out>.npz (rows per control step, see COLUMNS) for TWIP-ROS2's
twip_isaacsim_bridge/tools/analyze_timing.py --isaaclab-timing. The policy runs through TWIP-ROS2's
twip_controller.policy.TwipPolicy (the same CPU inference as the ROS node), so inference times compare.

    python scripts/tools/isaaclab_timing.py --checkpoint logs/skrl/twip/<run>/checkpoints/<ckpt>.pt \\
        --steps 3000 --out logs/timing/isaaclab_timing
"""

import argparse
import os
import sys
import time

import gymnasium as gym
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Twip-Locomotion-Play")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--steps", type=int, default=3000, help="control steps to record (after --warmup)")
parser.add_argument("--warmup", type=int, default=200)
parser.add_argument("--out", default="logs/timing/isaaclab_timing")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

import Twip.tasks  # noqa: F401,E402

sys.path.insert(0, os.path.expanduser("~/ros2_ws/src/TWIP-ROS2/twip_controller"))
from twip_controller.policy import TwipPolicy  # noqa: E402

COLUMNS = ["phys_end", "update_end", "obs_start", "obs_end", "obs_cpu", "infer_end",
           "process_start", "apply_first", "next_phys_start", "next_phys_end", "sim_t"]


def main():
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = 1
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        policy = TwipPolicy(args_cli.checkpoint)
        mono = time.monotonic

        # ---- wrap each stage; `ev` holds the latest wall time of each event
        ev = {"phys_start": [], "phys_end": [], "update_end": [], "apply": []}
        sim_step, scene_update = u.sim.step, u.scene.update
        obs_compute, process_action, apply_action = (u.observation_manager.compute, u.action_manager.process_action,
                                                     u.action_manager.apply_action)

        def timed_sim_step(*a, **k):
            ev["phys_start"].append(mono())
            r = sim_step(*a, **k)
            ev["phys_end"].append(mono())
            return r

        def timed_update(*a, **k):
            r = scene_update(*a, **k)
            ev["update_end"].append(mono())
            return r

        def timed_obs(*a, **k):
            ev["obs_start"] = mono()
            r = obs_compute(*a, **k)
            if torch.cuda.is_available():
                torch.cuda.synchronize()  # GPU work is async: time it to completion
            ev["obs_end"] = mono()
            return r

        def timed_process(*a, **k):
            ev["process_start"] = mono()
            return process_action(*a, **k)

        def timed_apply(*a, **k):
            ev["apply"].append(mono())
            return apply_action(*a, **k)

        u.sim.step, u.scene.update = timed_sim_step, timed_update
        u.observation_manager.compute = timed_obs
        u.action_manager.process_action, u.action_manager.apply_action = timed_process, timed_apply

        obs, _ = env.reset()
        rows, pending = [], None
        for k in range(args_cli.warmup + args_cli.steps):
            # observation -> policy (this step's obs came out of the previous env.step)
            o = obs["policy"][0].cpu().numpy()
            t_cpu = mono()
            action = policy.act(o)
            t_inf = mono()
            if pending is not None:
                pending.update(obs_cpu=t_cpu, infer_end=t_inf)
            for key in ("phys_start", "phys_end", "update_end", "apply"):
                ev[key] = []
            obs, *_ = env.step(torch.tensor(action, device=u.device, dtype=torch.float32).unsqueeze(0))
            # this env.step: its first substep is driven by `action`; it ends with the next obs
            if pending is not None and k >= args_cli.warmup:
                pending.update(process_start=ev["process_start"], apply_first=ev["apply"][0],
                               next_phys_start=ev["phys_start"][0], next_phys_end=ev["phys_end"][0])
                rows.append([pending[c] for c in COLUMNS])
            pending = {"phys_end": ev["phys_end"][-1], "update_end": ev["update_end"][-1], "obs_start": ev["obs_start"],
                       "obs_end": ev["obs_end"], "sim_t": float(u.episode_length_buf[0]) * u.step_dt}

        out = os.path.abspath(args_cli.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez_compressed(out, steps=np.array(rows, dtype=float), columns=np.array(COLUMNS),
                            physics_dt=u.physics_dt, decimation=u.cfg.decimation)
        print(f"[timing] {len(rows)} control steps -> {out}.npz", flush=True)
        env.close()


main()
