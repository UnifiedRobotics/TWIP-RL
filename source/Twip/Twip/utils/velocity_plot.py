# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class VelocityPlot:
    """Live-updating plot of commanded vs. estimated vs. ground-truth body velocity, plus the
    policy's actions.

    Tracks a single environment (``env_idx``) over a rolling time window. The "estimated"
    traces are read straight from the policy's own observations (``lin_vel_term`` --
    whichever body-velocity estimator is currently wired into ``ObservationsCfg``, e.g.
    `wheel_imu_lin_vel_x`, and ``ang_vel_term`` -- the IMU yaw rate), read via the
    observation manager's cached buffer so nothing is recomputed or perturbed. Ground
    truth comes from the "base" PVA (base_link axes) if the scene has one, else the robot's root
    (body_link), for reference only. The actions are each action term's processed actions
    (after scale and offset, e.g. wheel velocity targets [rad/s]), one trace per action dimension.

    Works with any actor driving `env.step()` -- a trained policy, a zero/random agent, or
    scripted actions -- since it only reads the observation manager and scene, not the agent.

    Samples are recorded every step (cheap), but the figure is only redrawn at ``redraw_hz``:
    matplotlib redraws are slow and would otherwise throttle the simulation.
    """

    def __init__(
        self,
        env: "ManagerBasedRLEnv",
        env_idx: int = 0,
        window_s: float = 10.0,
        lin_vel_term: str = "body_linear_velocity_x",
        ang_vel_term: str = "imu_angular_velocity",
        redraw_hz: float = 5.0,
    ):
        import matplotlib.pyplot as plt

        self._plt = plt
        self._env = env
        self._env_idx = env_idx
        self._lin_vel_term = lin_vel_term
        self._ang_vel_term = ang_vel_term
        self._dt = env.step_dt
        self._time = 0.0
        self._redraw_every = max(1, round(1.0 / (redraw_hz * self._dt)))
        self._steps = 0

        maxlen = max(1, int(window_s / self._dt))
        self._t = deque(maxlen=maxlen)
        self._cmd_lin = deque(maxlen=maxlen)
        self._est_lin = deque(maxlen=maxlen)
        self._true_lin = deque(maxlen=maxlen)
        self._cmd_ang = deque(maxlen=maxlen)
        self._meas_ang = deque(maxlen=maxlen)
        self._true_ang = deque(maxlen=maxlen)

        # one label per action dimension: the joint name if the term has them, else term[i]
        action_manager = env.action_manager
        self._action_terms = [action_manager.get_term(name) for name in action_manager.active_terms]
        self._action_labels = []
        for name, term in zip(action_manager.active_terms, self._action_terms):
            joint_names = getattr(term, "_joint_names", None)
            if joint_names is not None and len(joint_names) == term.action_dim:
                self._action_labels += list(joint_names)
            else:
                self._action_labels += [f"{name}[{i}]" for i in range(term.action_dim)]
        self._actions = [deque(maxlen=maxlen) for _ in self._action_labels]

        plt.ion()
        self._fig, (self._ax_lin, self._ax_ang, self._ax_act) = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
        self._fig.suptitle(f"env {env_idx}: commanded vs. body velocity, policy actions")

        (self._line_cmd_lin,) = self._ax_lin.plot([], [], "--", label="command v_x")
        (self._line_est_lin,) = self._ax_lin.plot([], [], "-", label=f"{lin_vel_term} v_x")
        (self._line_true_lin,) = self._ax_lin.plot([], [], ":", label="ground truth v_x")
        self._ax_lin.set_ylabel("forward velocity [m/s]")
        self._ax_lin.legend(loc="upper right")
        self._ax_lin.grid(True, alpha=0.3)

        (self._line_cmd_ang,) = self._ax_ang.plot([], [], "--", label="command yaw rate")
        (self._line_meas_ang,) = self._ax_ang.plot([], [], "-", label=f"{ang_vel_term} yaw rate")
        (self._line_true_ang,) = self._ax_ang.plot([], [], ":", label="ground truth yaw rate")
        self._ax_ang.set_ylabel("yaw rate [rad/s]")
        self._ax_ang.legend(loc="upper right")
        self._ax_ang.grid(True, alpha=0.3)

        self._line_actions = [self._ax_act.plot([], [], "-", label=label)[0] for label in self._action_labels]
        self._ax_act.set_ylabel("action (scaled)")
        self._ax_act.set_xlabel("time [s]")
        self._ax_act.legend(loc="upper right")
        self._ax_act.grid(True, alpha=0.3)

        self._fig.tight_layout()

    def update(self):
        """Append the latest sample (from the last `env.step()`) and redraw."""

        idx = self._env_idx
        terms = dict(self._env.observation_manager.get_active_iterable_terms(idx))

        cmd = terms["policy-velocity_commands"]  # [lin_vel_x, lin_vel_y, ang_vel_z], base_link
        est_lin = terms[f"policy-{self._lin_vel_term}"]  # [v_x]
        meas_ang = terms[f"policy-{self._ang_vel_term}"]  # [x, y, z]

        # ground truth: the wheel axle in base_link axes (the "base" PVA) if the scene has it,
        # otherwise the articulation root (body_link)
        if "base" in self._env.scene.keys():
            base = self._env.scene["base"].data
            true_lin = base.lin_vel_b.torch[idx]
            true_ang = base.ang_vel_b.torch[idx]
        else:
            root = self._env.scene["robot"].data
            true_lin = root.root_lin_vel_b.torch[idx]
            true_ang = root.root_ang_vel_b.torch[idx]

        self._time += self._dt
        self._t.append(self._time)
        self._cmd_lin.append(cmd[0])
        self._est_lin.append(est_lin[0])
        self._true_lin.append(true_lin[0].item())
        self._cmd_ang.append(cmd[2])
        self._meas_ang.append(meas_ang[2])
        self._true_ang.append(true_ang[2].item())
        actions = [v for term in self._action_terms for v in term.processed_actions[idx].tolist()]
        for buf, value in zip(self._actions, actions):
            buf.append(value)

        self._steps += 1
        if self._steps % self._redraw_every:
            return

        t = list(self._t)
        self._line_cmd_lin.set_data(t, self._cmd_lin)
        self._line_est_lin.set_data(t, self._est_lin)
        self._line_true_lin.set_data(t, self._true_lin)
        self._line_cmd_ang.set_data(t, self._cmd_ang)
        self._line_meas_ang.set_data(t, self._meas_ang)
        self._line_true_ang.set_data(t, self._true_ang)
        for line, buf in zip(self._line_actions, self._actions):
            line.set_data(t, buf)

        for ax in (self._ax_lin, self._ax_ang, self._ax_act):
            ax.relim()
            ax.autoscale_view()

        self._fig.canvas.draw_idle()
        self._fig.canvas.flush_events()

    def close(self):
        self._plt.close(self._fig)
