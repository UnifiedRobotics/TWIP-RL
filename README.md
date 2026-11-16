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
| `Twip-Locomotion-Train` | `TwipEnvCfg` | 4096 parallel envs, sensor noise + curriculum enabled. |
| `Twip-Locomotion-Play` | `TwipEnvCfg_PLAY` | 1 env, no pushes or curriculum, ±0.4 m/s / ±1 rad/s commands for manual evaluation (sensor noise stays on, as on the robot). |

Both use the PPO agent config at `source/Twip/Twip/tasks/manager_based/twip/agents/skrl_ppo_cfg.yaml`.



### Train

```bash
python scripts/skrl/train.py --task Twip-Locomotion-Train
```

Runs headless by default (Isaac Lab 3.0 removed `--headless`); add `--viz kit` to watch training.

Useful flags: `--num_envs <N>` (override env count), `--seed <N>`, `--max_iterations <N>`
(overrides the total timesteps from the agent config), `--video` (periodically record videos),
`--checkpoint <path>` (resume training from a checkpoint).

Checkpoints and logs are written under `logs/skrl/twip/<timestamp>_ppo_torch/`.

### Play

Runs the most recently trained checkpoint (or one you specify). `--viz kit` opens the simulator
window; without it the run is headless (the default since Isaac Lab 3.0):

```bash
python scripts/skrl/play_skrl.py --task Twip-Locomotion-Play --num_envs 4 --viz kit
```

To use a specific checkpoint instead of auto-discovering the latest one:

```bash
python scripts/skrl/play_skrl.py --task Twip-Locomotion-Play --num_envs 4 --viz kit \
    --checkpoint logs/skrl/twip/<timestamp>_ppo_torch/checkpoints/best_agent.pt
```

### Play with live velocity plot

Add `--plot` to open a live matplotlib window for environment 0, comparing commanded vs.
Kalman-estimated vs. simulator-ground-truth forward velocity and yaw rate:

```bash
python scripts/skrl/play_skrl.py --task Twip-Locomotion-Play --num_envs 4 --viz kit --plot
```


### Play with lidar export to ROS2

```bash
python scripts/skrl/play_lidar.py --task=Twip-Locomotion-Play --viz=kit --checkpoint=logs/skrl/twip/2026-09-04_13-15-40_ppo_torch/checkpoints/best_agent.pt --lidar_config=Example_Rotary
```

### Actuator experiments

Run a checkpoint through four fixed commands and record the wheel actuators. Each experiment
does a reset, then 2 s of balancing at zero command (not recorded), then 10 s at the command,
sampled every physics step (100 Hz):

| # | experiment | v_x | yaw rate |
|---|---|---|---|
| 1 | `stationary` | 0 | 0 |
| 2 | `forward` | `--vx` | 0 |
| 3 | `yaw` | 0 | `--wz` |
| 4 | `full` | `--vx` | `--wz` |

Isaac Lab (`--vx` / `--wz` default to the max of the command ranges):

```bash
python scripts/skrl/run_experiments.py --task Twip-Locomotion-Play \
    --checkpoint logs/skrl/twip/<run>/checkpoints/best_agent.pt [--experiments stationary,full]
```

ROS 2 stack in Isaac Sim (TWIP-ROS2; run with `bringup.launch.py use_sim_time:=true` up):

```bash
python3 ~/ros2_ws/src/TWIP-ROS2/twip_isaacsim_bridge/tools/actuator_experiments.py \
    --out ~/Projects/Twip/logs/experiments
```

Each run writes `logs/experiments/<stamp>_<isaaclab|ros>/<i>_<name>.csv` plus a `.json` with
the command, timing and whether the robot fell (a fall ends the experiment early). Both
sources share these columns:

| Column | Description |
|---|---|
| `t` | seconds since the command was applied |
| `cmd_vx`, `cmd_wz` | command |
| `{left,right}_pos`, `_vel`, `_acc` | wheel position [rad], velocity [rad/s], acceleration [rad/s²], where acceleration is a 1-step finite difference |
| `{left,right}_vel_target` | velocity target sent to the wheel [rad/s] |
| `{left,right}_effort` | measured wheel torque [N·m] (PhysX projected joint force, which is also `/joint_states` effort in the bridge) |

Isaac Lab also records `{left,right}_effort_model`, `action_*`, ground-truth `body_vx` and
`body_wz`, and `tilt_deg`. ROS also records `est_vx`. `effort_model` is the implicit actuator's
damping·(target − vel) estimate. It overstates the real torque by a large factor (the light wheel
reaches its target within one physics step), so use `effort`.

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

Defined in `source/Twip/Twip/tasks/manager_based/twip/twip_env_cfg.py`. Everything matches the
deployed ROS 2 stack (TWIP-ROS2: `tm151_node` → `state_estimator` → `twip_policy`), so a checkpoint
runs there unchanged.

**Robot and frames:** `source/Twip/assets/v2/twip.usd` (from TWIP-ROS2's `urdf/v2`). The
articulation root is `body_link`; `base_link`, `body_link` and `imu_link` share axes. All
observations, commands and rewards use **base_link's axes (ROS REP 103): X forward, Y left (wheel
axle), Z up**. `TwipSensorSyncCfg.imu_root_rot` is the root-to-`imu_link` rotation (identity); a
startup check stops training if the USD disagrees, e.g. if it wasn't re-exported after a URDF change. Both wheel joints turn
about +Y, so a positive wheel velocity rolls forward.

**Rates:** `sim.dt = 0.01` (100 Hz physics = the TM151 / wheel sensor rate), `decimation = 2` (50 Hz
policy). TWIP-ROS2 reads both from the run's `params/env.yaml` (`sensor_rate:=100 control_rate:=50`).
Episodes last 20 s. Actions are joint-velocity targets (scale 30) on `left_wheel_joint` /
`right_wheel_joint`, applied with a random 0–50 ms delay.

**Sensors** (`mdp.TwipSensorSync`, sampled every physics step with a 0–10 ms random delay):
- **IMU:** a PVA sensor on `imu_link` (base_link axes). Only what the real TM151 outputs is used:
  gyro, accelerometer (specific force: +9.81 on Z at rest) and orientation. Projected gravity and the
  gravity-compensated acceleration are computed from the orientation, as on the robot.
- **Wheel encoders:** the joint velocities.
- **Velocity:** a wheel + IMU Kalman filter (the same filter as TWIP-ROS2's `state_estimator`).
- **Noise:** based on the TM151 measured at rest, ×5 for motor vibration, plus per-episode biases:
  - gyro: σ 0.01 rad/s, bias ±0.005 rad/s;
  - accel: σ 0.1 m/s², bias ±0.05 m/s²;
  - orientation: σ 0.2°, tilt bias ≤ 1°;
  - wheels: σ 0.05 rad/s (a placeholder until the CAN data is known).

  The policy and the Kalman filter see the same corrupted sample.

**Observations** (policy group; function names as TWIP-ROS2's `obs_layout.py` expects):

| Term | Function | Description |
|---|---|---|
| `imu_angular_velocity` | `synced_imu_ang_vel` | gyro [rad/s] |
| `imu_linear_acceleration` | `synced_imu_lin_acc_comp` | gravity-compensated acceleration f + 9.81·g [m/s²] |
| `orientation` | `synced_imu_quat` | IMU orientation, XYZW, w ≥ 0 |
| `projected_gravity` | `synced_projected_gravity` | R(q)ᵀ(0, 0, −1), from the IMU orientation |
| `lin_vel` | `synced_lin_vel_x` | Kalman-filtered forward velocity [m/s] |
| `velocity_commands` | `generated_commands` | `[v_x, 0, yaw rate]` |
| `joint_vel` | `synced_joint_vel` | wheel velocities [rad/s] |
| `actions` | `last_action` | past actions covering the action delay (3 at 50 Hz) |

**Commands** (`mdp.TwipVelocityCommand`): forward velocity `lin_vel_x` and yaw rate. **Heading
hold** is on. The sampled yaw rate is a reference that moves a target heading. The commanded yaw
rate is `clip(ω_ref + k·wrap(target − heading), ±2 rad/s)` (k = 1, error clamped to 0.5 rad), so a
zero yaw-rate command holds heading and disturbances get corrected. TWIP-ROS2's `twip_policy`
applies the same law (`heading_hold`).

**Rewards** use ground truth from a second PVA (`base`: the wheel axle in base_link axes, never
observed):

| Term | Weight | Description |
|---|---|---|
| `track_lin_vel_x` | +1.0 | exponential-kernel tracking of the forward velocity command |
| `track_ang_vel_z` | +1.0 | exponential-kernel tracking of the yaw-rate command (includes the heading correction) |
| `flat_orientation_l2` | curriculum | penalizes tilt away from upright |
| `dof_acc_l2`, `action_rate_l2` | curriculum | smoothness penalties, enabled in stage 3 |
| `terminated` | −50.0 | falling over |

**Terminations:** `time_out` (20 s) and `bad_orientation` (tilt > 40°, 45° from stage 4).

**Curriculum** (env steps at 50 Hz):
- from 0: zero commands, balance only;
- from 21k: half-range commands;
- from 42k: full range (±0.8 m/s, ±2 rad/s);
- from 67k: smoothness penalties on;
- from 100k: turbo forward range.

The policy's exploration noise is reset at each stage.

**Domain randomization:** contact friction, body/wheel mass, inertia, body COM, wheel damping,
joint friction and armature; random pushes every 4–8 s.

**PPO agent** (`agents/skrl_ppo_cfg.yaml`): `[128, 128]` ELU MLPs, `rollouts: 54`,
`learning_epochs: 5`, `mini_batches: 4`, `discount_factor: 0.994`, `gae_lambda: 0.970` (the tuned
60 Hz horizons kept in seconds at 50 Hz), learning rate 3e-4 with KL-adaptive scheduling,
`timesteps: 133000`.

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
