"""Compare tilt-estimator variants against simulator ground truth while the robot balances and drives.

A privileged (ground-truth) balancing controller keeps every env upright while tracking random
forward-speed and yaw-rate commands, so the IMU sees realistic balancing accelerations. Every
estimator variant is fed the same raw IMU + wheel samples every physics step, exactly as the
training sensor sync / deployed state estimator would see them, and its estimated gravity
direction is compared with the true one.

Usage (Isaac Lab python):
    python scripts/tools/eval_tilt_estimator.py [--num_envs 64] [--seconds 20]
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--check_model", action="store_true", help="also score the motion model with true orientation")
parser.add_argument("--settle_s", type=float, default=0.5, help="ignore this long after each reset")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import math  # noqa: E402

import torch  # noqa: E402

import Twip.tasks  # noqa: E402,F401
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from Twip.tasks.manager_based.twip.mdp.observations import (  # noqa: E402
    ImuOrientationEstimator,
    imu_motion_acceleration,
    wheel_forward_speed,
)
from Twip.tasks.manager_based.twip.twip_env_cfg import TwipEnvCfg  # noqa: E402

WHEEL_RADIUS = 0.05
HALF_TRACK = 0.084
ACTION_SCALE = 30.0

# name: (tilt_kp, motion_comp terms, tick mode, derivative low-pass tau [s] or 0)
ALL = ("forward", "turn", "lever_arm")
VARIANTS = {"tick, no correction (2026-09-04 training)": (0.0, (), True, 0.0)}
for kp in (0.5, 1.0, 2.0, 4.0):
    VARIANTS[f"kp {kp}, no motion comp"] = (kp, (), False, 0.0)
    VARIANTS[f"kp {kp}, lever_arm only"] = (kp, ("lever_arm",), False, 0.0)
    VARIANTS[f"kp {kp}, all, raw rates"] = (kp, ALL, False, 0.0)
    VARIANTS[f"kp {kp}, all, rates LP 20 ms"] = (kp, ALL, False, 0.02)
    VARIANTS[f"kp {kp}, all, rates LP 40 ms"] = (kp, ALL, False, 0.04)

MODEL_CHECKS = {
    "none": (),
    "forward": ("forward",),
    "turn": ("turn",),
    "lever_arm": ("lever_arm",),
    "forward+turn": ("forward", "turn"),
    "all": ("forward", "turn", "lever_arm"),
}
model_res = {}
vres = {}
fwd_state = {"v_true_prev": None}

cfg = TwipEnvCfg()
cfg.scene.num_envs = args.num_envs
# One control step per physics step, no latency: the controller is privileged and only has to keep
# the robots up; the estimators get every physics-rate sample.
cfg.decimation = 1
cfg.sim.render_interval = 1
cfg.actions.joint_velocity.max_delay_s = 0.0
cfg.sensor_sync.max_obs_delay_s = 0.0
cfg.observations.policy.actions.history_length = 1
cfg.curriculum = None
cfg.terminations.time_out = None
env = ManagerBasedRLEnv(cfg)

robot = env.scene["robot"]
imu = env.scene["imu"]
wheel_ids, _ = robot.find_joints(["left_wheel_joint", "right_wheel_joint"])
dt = env.physics_dt
n = env.num_envs
dev = env.device
imu_offset = torch.tensor([0.0, 0.0626, 0.087], device=dev)

estimators = {name: ImuOrientationEstimator(n, dev, tilt_kp=kp) for name, (kp, *_rest) in VARIANTS.items()}
lp_rates = {}  # tau -> (gyro_dot, v_fwd_dot), first-order low-passed
prev_gyro = torch.zeros(n, 3, device=dev)
prev_v = torch.zeros(n, device=dev)
err_sum = {name: 0.0 for name in VARIANTS}
err_sq = {name: 0.0 for name in VARIANTS}
err_max = {name: 0.0 for name in VARIANTS}
count = 0
ctl = {"theta": 0.0, "theta_dot": 0.0, "v_err": 0.0, "gyro": 0.0, "acc_dev": 0.0}

# balancing controller state / commands
v_cmd = torch.zeros(n, device=dev)
v_ref = torch.zeros(n, device=dev)
yaw_ref = torch.zeros(n, device=dev)
G, L, K, C, KV = 9.81, 0.07, 100.0, 15.0, 0.25


def resample(ids):
    v_ref[ids] = (torch.rand(len(ids), device=dev) * 2 - 1) * 0.8
    yaw_ref[ids] = (torch.rand(len(ids), device=dev) * 2 - 1) * 2.0


obs, _ = env.reset()
resample(torch.arange(n, device=dev))
steps = int(args.seconds / dt)
falls = 0
for k in range(steps):
    if k % int(2.0 / dt) == 0:
        resample(torch.arange(n, device=dev))

    # --- privileged controller (ground truth tilt) ---
    g_true = robot.data.projected_gravity_b.torch
    omega = robot.data.root_ang_vel_b.torch
    theta = torch.atan2(g_true[:, 1], -g_true[:, 2])  # forward lean
    theta_dot = -omega[:, 0]
    jv = robot.data.joint_vel.torch[:, wheel_ids]
    v_meas = wheel_forward_speed(jv.mean(dim=-1), omega[:, 0], WHEEL_RADIUS)
    theta_ref = torch.clamp(KV * (v_ref - v_meas), -0.15, 0.15)
    th_e = theta - theta_ref
    v_cmd = torch.clamp(v_cmd + dt * (G * th_e + L * (K * th_e + C * theta_dot)), -1.4, 1.4)
    rolling = -v_cmd / WHEEL_RADIUS - omega[:, 0]  # joint vel = rolling rate - body pitch rate
    diff = yaw_ref * HALF_TRACK / WHEEL_RADIUS
    action = torch.stack([rolling - diff, rolling + diff], dim=-1) / ACTION_SCALE
    obs, _, terminated, _, _ = env.step(torch.clamp(action, -1.0, 1.0))

    reset_ids = (env.episode_length_buf == 0).nonzero().squeeze(-1)
    falls += int(terminated.sum())
    v_cmd[reset_ids] = 0.0

    # --- estimators on the raw physics-rate samples ---
    gyro = imu.data.ang_vel_b.torch
    accel = imu.data.lin_acc_b.torch
    jv = robot.data.joint_vel.torch[:, wheel_ids]
    v_fwd = wheel_forward_speed(jv.mean(dim=-1), gyro[:, 0], WHEEL_RADIUS)
    gyro_dot = (gyro - prev_gyro) / dt
    v_fwd_dot = (v_fwd - prev_v) / dt
    gyro_dot[reset_ids] = 0.0
    v_fwd_dot[reset_ids] = 0.0
    prev_gyro, prev_v = gyro.clone(), v_fwd.clone()
    for tau in {v[3] for v in VARIANTS.values() if v[3] > 0}:
        a_lp = dt / (tau + dt)
        gd, vd = lp_rates.get(tau, (torch.zeros_like(gyro_dot), torch.zeros_like(v_fwd_dot)))
        gd, vd = gd * (1 - a_lp) + a_lp * gyro_dot, vd * (1 - a_lp) + a_lp * v_fwd_dot
        gd[reset_ids] = 0.0
        vd[reset_ids] = 0.0
        lp_rates[tau] = (gd, vd)

    g_true = robot.data.projected_gravity_b.torch
    alive = (env.episode_length_buf * dt > args.settle_s)
    if args.check_model and alive.any():
        # residual of the motion model given the TRUE orientation: accel - motion - (-g)
        q_true = robot.data.root_quat_w.torch
        target = accel + 9.81 * g_true  # = true kinematic acceleration at the IMU
        for name, terms in MODEL_CHECKS.items():
            m = imu_motion_acceleration(q_true, gyro, gyro_dot, v_fwd, v_fwd_dot, imu_offset,
                                        forward="forward" in terms, turn="turn" in terms, lever_arm="lever_arm" in terms)
            res = (target - m)[alive]
            model_res[name] = model_res.get(name, 0.0) + float((res ** 2).sum(-1).sum())
        # wheel speed formula vs true axle speed along the heading
        h_w = robot.data.root_link_quat_w.torch.new_zeros(n, 3)
        fwd = torch.tensor([0.0, 1.0, 0.0], device=dev).expand(n, -1)
        from isaaclab.utils import math as mu
        h_w = mu.quat_apply(q_true, fwd); h_w[:, 2] = 0; h_w = h_w / h_w.norm(dim=-1, keepdim=True)
        v_true = (robot.data.root_link_lin_vel_w.torch * h_w).sum(-1)
        # forward term from the true axle acceleration, and from low-passed wheel derivatives
        if fwd_state["v_true_prev"] is None:
            fwd_state["v_true_prev"] = v_true.clone()
        v_true_dot = (v_true - fwd_state["v_true_prev"]) / dt
        fwd_state["v_true_prev"] = v_true.clone()
        variants_v = {"true v_dot": v_true_dot, "raw v_dot": v_fwd_dot}
        for tau in (0.01, 0.02, 0.04):
            key = f"lp{tau}"
            a = dt / (tau + dt)
            fwd_state[key] = fwd_state.get(key, torch.zeros(n, device=dev)) * (1 - a) + a * v_fwd_dot
            variants_v[f"v_dot LP tau={tau}"] = fwd_state[key]
        for vn, vd in variants_v.items():
            m = imu_motion_acceleration(q_true, gyro, gyro_dot, v_fwd, vd, imu_offset, forward=True, turn=True, lever_arm=True)
            res = (target - m)[alive]
            model_res[f"all, {vn}"] = model_res.get(f"all, {vn}", 0.0) + float((res ** 2).sum(-1).sum())
        jm = jv.mean(dim=-1)
        cands = {"-(q+wx)R": -(jm + gyro[:, 0]) * 0.05, "-(q-wx)R": -(jm - gyro[:, 0]) * 0.05,
                 "-qR": -jm * 0.05, "+(q+wx)R": (jm + gyro[:, 0]) * 0.05}
        for cn, cv in cands.items():
            vres[cn] = vres.get(cn, 0.0) + float(((cv - v_true)[alive] ** 2).sum())
    all_ids = torch.arange(n, device=dev)
    for name, (kp, terms, tick, tau) in VARIANTS.items():
        est = estimators[name]
        if reset_ids.numel():
            est.reset(reset_ids)
        uninit = ~est.orientation_initialized
        if uninit.any():
            est.initialize_orientation_from_accel(accel, all_ids[uninit])
        step_ids = all_ids[~uninit]
        if tick:  # one integration per 2 physics steps (30 Hz control at 1/60, legacy)
            if k % 2 == 0 and step_ids.numel():
                est.integrate_gyro(gyro, 2 * dt, step_ids)
        elif step_ids.numel():
            motion = None
            if terms:
                gd, vd = lp_rates[tau] if tau > 0 else (gyro_dot, v_fwd_dot)
                motion = imu_motion_acceleration(
                    est.q_wb, gyro, gd, v_fwd, vd, imu_offset,
                    forward="forward" in terms, turn="turn" in terms, lever_arm="lever_arm" in terms,
                )
            est.integrate_gyro(gyro, dt, step_ids, accel, motion)
        if alive.any():
            cos = (est.projected_gravity() * g_true).sum(-1).clamp(-1.0, 1.0)
            e = torch.rad2deg(torch.acos(cos))[alive]
            err_sum[name] += float(e.sum())
            err_sq[name] += float((e * e).sum())
            err_max[name] = max(err_max[name], float(e.max()))
    count += int(alive.sum())
    if alive.any():
        ctl["theta"] += float((torch.rad2deg(theta)[alive] ** 2).sum())
        ctl["theta_dot"] += float((theta_dot[alive] ** 2).sum())
        ctl["v_err"] += float(((v_ref - v_meas)[alive] ** 2).sum())
        ctl["gyro"] += float((torch.linalg.norm(gyro, dim=-1)[alive] ** 2).sum())
        ctl["acc_dev"] += float(((torch.linalg.norm(accel, dim=-1) - 9.81)[alive] ** 2).sum())

sim_s = steps * dt
print(f"\nRESULT {n} envs x {sim_s:.0f} s, {falls} falls ({falls / (n * sim_s / 60):.2f} per env-minute), "
      f"{count} samples")
print("RESULT controller RMS: " + ", ".join(f"{k}={math.sqrt(v / max(count, 1)):.3f}" for k, v in ctl.items())
      + "   (theta deg, theta_dot rad/s, v_err m/s, |gyro| rad/s, |accel|-g m/s^2)")
print(f"RESULT {'variant':45s} {'mean':>7s} {'RMS':>7s} {'max':>7s}   [deg, estimated vs true gravity]")
for name in VARIANTS:
    mean = err_sum[name] / max(count, 1)
    rms = math.sqrt(err_sq[name] / max(count, 1))
    print(f"RESULT {name:45s} {mean:7.2f} {rms:7.2f} {err_max[name]:7.2f}")
for cn, v in vres.items():
    print(f"RESULT wheel speed {cn:10s} vs true axle speed RMS: {math.sqrt(v / max(count, 1)):.4f} m/s")
if model_res:
    for name, v in model_res.items():
        print(f"RESULT motion-model residual RMS [{name:14s}]: {math.sqrt(v / max(count, 1)):.3f} m/s^2")
env.close()
app.close()
