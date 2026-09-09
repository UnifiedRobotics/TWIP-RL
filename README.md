# Twip

An Isaac Lab extension for training a two-wheeled inverted pendulum (TWIP) robot to balance and
follow forward-velocity / yaw-rate commands, using reinforcement learning (skrl + PPO). The
policy is trained against a sim-to-real-friendly Kalman-filtered velocity estimate (wheel
encoders + IMU) rather than simulator ground truth.

Developed as a standalone project outside the core Isaac Lab repository.

## Installation

- Install Isaac Lab by following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
  We recommend using the conda or uv installation, as it simplifies calling Python scripts from
  the terminal.

- Clone or copy this repository separately from the Isaac Lab installation (i.e. outside the
  `IsaacLab` directory).

- Using a python interpreter that has Isaac Lab installed, install this package in editable
  mode:

    ```bash
    # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in
    # a python venv or conda env
    python -m pip install -e source/Twip
    ```

- Verify the extension is registered correctly:

    ```bash
    python scripts/list_envs.py
    ```

  You should see `Twip-Locomotion-Train` and `Twip-Locomotion-Play` listed.

## Usage

Two gym tasks are registered (`source/Twip/Twip/tasks/manager_based/twip/__init__.py`):

| Task ID | Env config | Notes |
|---|---|---|
| `Twip-Locomotion-Train` | `TwipEnvCfg` | 4096 parallel envs, observation noise + curriculum enabled. |
| `Twip-Locomotion-Play` | `TwipEnvCfg_PLAY` | 4 envs, noise/curriculum disabled, wider command range for manual evaluation. |

Both use the PPO agent config at `source/Twip/Twip/tasks/manager_based/twip/agents/skrl_ppo_cfg.yaml`.



### Train

```bash
python scripts/skrl/train_skrl.py --task Twip-Locomotion-Train --headless
```

Useful flags: `--num_envs <N>` (override env count), `--seed <N>`, `--max_iterations <N>`
(overrides the total timesteps from the agent config), `--video` (periodically record videos),
`--checkpoint <path>` (resume training from a checkpoint).

Checkpoints and logs are written under `logs/skrl/twip/<timestamp>_ppo_torch/`.

### Play

Runs the most recently trained checkpoint (or one you specify) with the simulator UI visible:

```bash
python scripts/skrl/play_skrl.py --task Twip-Locomotion-Play --num_envs 4
```

To use a specific checkpoint instead of auto-discovering the latest one:

```bash
python scripts/skrl/play_skrl.py --task Twip-Locomotion-Play --num_envs 4 \
    --checkpoint logs/skrl/twip/<timestamp>_ppo_torch/checkpoints/best_agent.pt
```

### Play with live velocity plot

Add `--plot` to open a live matplotlib window for environment 0, comparing commanded vs.
Kalman-estimated vs. simulator-ground-truth forward velocity and yaw rate:

```bash
python scripts/skrl/play_skrl.py --task Twip-Locomotion-Play --num_envs 4 --plot
```


### Play with lidar export to ROS2

```bash
python scripts/skrl/play_lidar.py --task=Twip-Locomotion-Play --viz=kit --checkpoint=logs/skrl/twip/2026-09-04_13-15-40_ppo_torch/checkpoints/best_agent.pt --lidar_config=Example_Rotary
```

### Sanity-check agents

These step the environment with dummy actions to confirm it's wired up correctly (no trained
policy required); `--plot` works here too.

```bash
# zero-action agent
python scripts/zero_agent.py --task Twip-Locomotion-Train

# random-action agent
python scripts/random_agent.py --task Twip-Locomotion-Train --plot
```

## Training configuration summary

Defined in `source/Twip/Twip/tasks/manager_based/twip/twip_env_cfg.py`.

**Environment:** `episode_length_s = 20.0`, `decimation = 2`, `sim.dt = 1/60 s` (~33.3 ms control
step). Action space is joint-velocity control (scale 30.0) on `left_wheel_joint` /
`right_wheel_joint`. Body-frame convention: X = lateral (wheel axle), Y = forward, Z = up.
Velocity commands (`lin_vel_x`, `lin_vel_y`, `ang_vel_z`) resample every 10 s; `lin_vel_x` stays
fixed at 0 (no lateral motion), 2% of envs are commanded to stand still.

**Observations** (policy group, ±0.001 uniform noise on most terms):

| Term | Source | Description |
|---|---|---|
| `imu_angular_velocity` | `mdp.imu_ang_vel` | IMU angular velocity, sensor frame. |
| `imu_linear_acceleration` | `mdp.imu_lin_acc` | IMU proper (uncompensated) linear acceleration. |
| `lin_vel` | `mdp.kalman_body_lin_vel` | Kalman-filtered `[v_y, v_z]` estimate fusing wheel encoders + IMU — see [source/Twip/Twip/tasks/manager_based/twip/mdp/observations.py](source/Twip/Twip/tasks/manager_based/twip/mdp/observations.py). |
| `velocity_commands` | `mdp.generated_commands` | Current `[lin_vel_x, lin_vel_y, ang_vel_z]` command. |
| `joint_pos` / `joint_vel` | `mdp.joint_pos` / `mdp.joint_vel` | Wheel joint state. |
| `actions` | `mdp.last_action` | Previous action applied. |

**Rewards:**

| Term | Weight | Description |
|---|---|---|
| `track_lin_vel_y` | +1.0 | Exponential-kernel tracking of commanded forward velocity. |
| `track_ang_vel_z` | +1.2 | Exponential-kernel tracking of commanded yaw rate. |
| `flat_orientation_l2` | -1e-5 | Penalizes tilt away from upright. |
| `dof_acc_l2` | -1e-5 | Penalizes large wheel accelerations. |
| `action_rate_l2` | -5e-3 | Penalizes jerky (fast-changing) actions. |
| `terminated` | -50.0 | Large penalty for a non-timeout termination (falling over). |

**Terminations:** `time_out` (episode reaches 20 s — not a failure) and `bad_orientation`
(terminates once the robot tilts more than 35° from upright).

**Events (on reset):** `reset_base` randomizes root x/y position (±0.1 m) and yaw (±π), zeroing
all velocities; `reset_robot_joints` randomizes wheel joint position by up to ±20% of default.

**Curriculum:** `command_stage_1` widens the forward-velocity command range to `(-0.5, 0.5)`
m/s from the start of training (disabled entirely in the `Play` config).

**PPO agent** (`agents/skrl_ppo_cfg.yaml`): `[128, 128]` ELU policy/value MLPs, `rollouts: 32`,
`learning_epochs: 5`, `mini_batches: 4`, `discount_factor: 0.99`, `gae_lambda: 0.95`,
`learning_rate: 3e-4` with KL-adaptive scheduling, `timesteps: 40000` total by default.

## Set up IDE (Optional)

To setup the IDE, please follow these instructions:

- Run VSCode Tasks, by pressing `Ctrl+Shift+P`, selecting `Tasks: Run Task` and running the
  `setup_python_env` task from the dropdown menu. You'll be prompted for the absolute path to
  your Isaac Sim installation.

If everything executes correctly, it creates a `.python.env` file in the `.vscode` directory,
containing python paths to all extensions provided by Isaac Sim and Omniverse — this enables
indexing for intelligent suggestions while writing code.

## Setup as Omniverse Extension (Optional)

An example UI extension loads on enabling this extension, defined in
`source/Twip/Twip/ui_extension_example.py`.

To enable it:

1. **Add the search path of this repository** to the extension manager:
    - Navigate to the extension manager via `Window` -> `Extensions`.
    - Click the **Hamburger Icon**, then `Settings`.
    - Under `Extension Search Paths`, add the absolute path to this repository's `source`
      directory.
    - If not already present, also add the path to Isaac Lab's extension directory
      (`IsaacLab/source`).
    - Click the **Hamburger Icon**, then `Refresh`.

2. **Search and enable the extension**:
    - Find it under the `Third Party` category.
    - Toggle it on.

## Code formatting

We use pre-commit to automatically format code.

```bash
pip install pre-commit
pre-commit run --all-files
```

## Troubleshooting

### Pylance missing indexing of extensions

In some VSCode versions, indexing of part of the extensions is missing. Add the path to this
extension in `.vscode/settings.json` under `"python.analysis.extraPaths"`:

```json
{
    "python.analysis.extraPaths": [
        "<path-to-ext-repo>/source/Twip"
    ]
}
```

### Pylance crash

A crash in `pylance` is likely caused by too many indexed files running the process out of
memory. Try excluding unused Omniverse packages in `.vscode/settings.json` under
`"python.analysis.extraPaths"`, e.g.:

```json
"<path-to-isaac-sim>/extscache/omni.anim.*"         // Animation packages
"<path-to-isaac-sim>/extscache/omni.kit.*"          // Kit UI tools
"<path-to-isaac-sim>/extscache/omni.graph.*"        // Graph UI tools
"<path-to-isaac-sim>/extscache/omni.services.*"     // Services tools
```
