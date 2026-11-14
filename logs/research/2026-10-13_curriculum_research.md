# Plan: replace the fixed-schedule command curriculum

## Context
Run `2026-10-13_14-25-12` learns zero-command balancing well (stage 1, 0–20k steps). When commands
switch on at 20k, tracking collapses and recovers very slowly. `track_lin_vel_y` only goes from
0.47 to 0.53 over 35k steps, and the same drop repeats at stage 3 (60k).

**Diagnosis (from this run's TensorBoard log):**
1. **Exploration collapsed in stage 1.** `Policy / Standard deviation` fell from 0.50 to **0.0063** by 20k
   and only reached 0.011 by 76k. With zero commands the optimal policy is deterministic, so PPO
   shrank its noise to nothing, and it couldn't explore driving afterwards. Nothing stops this:
   `min_log_std: -20`.
2. **The learning rate got stuck, as a side effect of 1.** KLAdaptiveLR fell from 5e-3 to 1e-4 during stage 1 and
   stayed around 1e-4 to 2e-4. With σ ≈ 0.006, a tiny change in the policy's mean is a large KL divergence
   (KL ∝ Δμ²/σ²), so the scheduler keeps the rate low. Resetting the learning rate would be undone
   within a few updates, and it would treat the symptom, not the cause.
3. **The observation normalizer froze on zero commands.** skrl's `RunningStandardScaler` keeps cumulative
   statistics. After ~82M samples of zero commands, the command inputs' variance is ≈ 0. Every nonzero
   command then normalizes to the ±5 clip limit, so early in stage 2 the policy sees only the
   command's *sign*. It recovers only as new data slowly dilutes the old.

**Answer to "is full range from the start best?"**
- **Fixed-schedule curricula are not the documented best practice.** The curricula that work are *adaptive*:
  they widen difficulty when the policy succeeds, and never start from a degenerate (all-zero) task.
- **Isaac Lab's own velocity tasks use the full command range from step 0** (±1 m/s, ±1 rad/s) and
  curriculum only over terrain, per robot and gated on performance
  (`isaaclab_tasks/.../locomotion/velocity/velocity_env_cfg.py`).
- **Rudin et al. (CoRL 2021, legged_gym)** also used a command curriculum. It is gated on performance:
  it widens `lin_vel_x` by ±0.5 m/s whenever mean tracking reward exceeds 80% of the maximum.
- **Margolis et al. (RSS 2022)** show that an adaptive grid curriculum over velocity commands beats a box-shaped one,
  and is needed for *high* speeds (3.9 m/s). Their robot without a curriculum failed at those speeds.
- **Why a staged switch is costly:** loss of plasticity and primacy bias (Nikishin et al. ICML 2022, Dohare et al.
  Nature 2024) show networks over-fit early training data and learn later tasks slowly. That's what
  happens at each stage switch here.
- **For TWIP's modest range (±0.8 m/s, ±2 rad/s) the full range from the start is the simplest correct choice.** It matches
  what worked for you before. If high speeds don't learn, the next step is a *performance-gated* curriculum
  that never starts from zero.

## Changes

**1. Command ranges from step 0** in `source/Twip/Twip/tasks/manager_based/twip/twip_env_cfg.py`
(`CommandsCfg.base_velocity`):
- `lin_vel_y=(-0.8, 0.8)`, `ang_vel_z=(-2.0, 2.0)`.
- `rel_standing_envs=0.2`, up from 0.02. One env in five practices pure balancing, which is the useful part of stage 1.
- `resampling_time_range=(2.0, 8.0)`, from 10 s. Commands change several times per 20 s episode, like a joystick
  (README item 9). It was already planned for stage 4.

**2. Remove the fixed-schedule terms from `CurriculumCfg`.** Delete:
- the command stages: `vel/ang_command_stage_1/2/3`, `command_rate`;
- the reward-weight on/off terms: `disable_*`, `enable_*`, `prioritize_*`.

They depend on their order in the file, and switching rewards on and off mid-run causes the same
re-learning hit. Set the final weights directly in `RewardsCfg`:
- `flat_orientation_l2 -1e-3`
- `action_rate_l2 -1e-4`
- `dof_acc_l2 -1e-4`

These are the values your stages ended at. `CurriculumCfg` can stay as an empty class, or set `curriculum = None`.
`mdp/curriculum.py: set_curr_param` stays available for later.

**3. Exploration floor** in `agents/skrl_ppo_cfg.yaml`:
- `models.policy.min_log_std: -2.3` (σ ≥ 0.1, about 3 rad/s of wheel-speed noise during training only).
- Deployment uses the mean action, so the floor doesn't affect the robot. It keeps PPO exploring, and keeps
  KL-adaptive learning-rate steps meaningful.

**4. Restore the 60 Hz horizons** in `agents/skrl_ppo_cfg.yaml`:
- `discount_factor 0.995`, `gae_lambda 0.975`, `rollouts 64`. The current 0.99/0.95/32 halves the look-ahead in seconds.
- Keep `timesteps` at your chosen value, noting that `timesteps / rollouts` = number of updates.

**Not doing now:** a performance-gated command curriculum (legged_gym style, starting at ±0.4 and never 0).
Add it only if step 1 fails to learn the upper speed range.

## Verification
1. Check that the env builds: run the scratchpad smoke test, or `train.py --num_envs 64 --max_iterations 2`. Confirm no curriculum terms
   are active and the commands span the full range.
2. Full training run. Compare it in TensorBoard against `2026-10-13_14-25-12` at equal steps:
   - `track_lin_vel_y` and `track_ang_vel_z` rise with no collapse;
   - `Policy / Standard deviation` stays ≥ 0.1;
   - the learning rate doesn't sit pinned near 1e-4.
3. Play the checkpoint (`play.py --task Twip-Locomotion-Play`), then the ROS stack with
   `closed_loop_eval.py`: no falls, and the distance close to commanded.

## Sources
- Rudin et al., *Learning to Walk in Minutes…*, CoRL 2021: https://proceedings.mlr.press/v164/rudin22a ;
  legged_gym `update_command_curriculum`: https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py
- Margolis et al., *Rapid Locomotion via RL*, RSS 2022: https://arxiv.org/pdf/2205.02824
- Narvekar et al., *Curriculum Learning for RL Domains*, JMLR 2020: https://jmlr.org/papers/v21/20-212.html
- Portelas et al., *Automatic Curriculum Learning for Deep RL*, IJCAI 2020: https://www.ijcai.org/proceedings/2020/671
- Nikishin et al., *The Primacy Bias in Deep RL*, ICML 2022: https://proceedings.mlr.press/v162/nikishin22a.html
- Dohare et al., *Loss of plasticity in deep continual learning*, Nature 2024: https://www.amii.ca/research/loss-of-plasticity-in-deep-continual-learning
