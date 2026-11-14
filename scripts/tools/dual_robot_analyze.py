"""Compare the two recordings of scripts/tools/dual_robot_compare.py side by side.

    python scripts/tools/dual_robot_analyze.py logs/dual_robot/<stamp>      (prefix, either .npz file or <stamp>_*.npz)
    python scripts/tools/dual_robot_analyze.py logs/dual_robot/              (latest recording in the directory)
        [--table] [--save out.png] [--no-show]

Plots, over time since both robots were released, the commanded value, each robot's ground truth
and each robot's estimate (what its policy observed) for: forward speed (Kalman v_x), yaw rate
(IMU) and lean (IMU orientation, Isaac Lab robot; no command). Axes are base_link's (X forward). Respawns are marked. The figure is saved next to
the recording (<stamp>_plot.png) and shown.

--table also prints, per robot and time window: tilt-estimate error, wheel chatter (wheel-velocity
change per control step), wheel slip (|wheel speed - body speed|), command tracking and falls.
"""

import argparse
import sys

import numpy as np

WHEEL_RADIUS = 0.05
WINDOW_S = 10.0


def load(prefix, name):
    return dict(np.load(f"{prefix}_{name}.npz"))


def metrics(d):
    """Windows start at the release (both robots let go together); times are relative to it."""
    t0 = float(d["release_t"]) if "release_t" in d and np.isfinite(d["release_t"]) else float(d["phys_t"][0])
    t = d["phys_t"] - t0
    wheel_vel = d["phys_wheel_vel"]
    ang = d["phys_ang_vel_b"]
    v_body = d["phys_lin_vel_b"][:, 0]
    # wheels turn about +Y (positive = forward), relative to the body pitching about the same axle
    v_wheel = (wheel_vel.mean(1) + ang[:, 1]) * WHEEL_RADIUS
    true_lean = d["phys_lean"]
    ct = d["ctrl_t"] - t0
    est = d["ctrl_est_lean"] if "ctrl_est_lean" in d else np.full(len(ct), np.nan)
    true_at_ctrl = np.interp(ct, t, true_lean)
    cmd = d["ctrl_command"]
    rows = []
    for a in np.arange(0.0, t[-1], WINDOW_S):
        p = (t >= a) & (t < a + WINDOW_S)
        c = (ct >= a) & (ct < a + WINDOW_S)
        if p.sum() < 10 or c.sum() < 5:
            continue
        chatter = np.abs(np.diff(wheel_vel[p][::2], axis=0)).mean()
        rows.append({
            "window": f"{a:5.0f}-{a + WINDOW_S:3.0f}s",
            "lean": true_lean[p].mean(), "lean_p95": np.percentile(np.abs(true_lean[p]), 95),
            "tilt_err": np.abs(est[c] - true_at_ctrl[c]).mean(),
            "chatter": chatter, "slip": np.abs(v_wheel[p] - v_body[p]).mean(),
            "v_err": np.abs(np.interp(t[p], ct, cmd[:, 0]) - v_body[p]).mean(),
            "w_err": np.abs(np.interp(t[p], ct, cmd[:, 2]) - ang[p, 2]).mean(),
            "cmd": f"v {cmd[c, 0].mean():+.2f} w {cmd[c, 2].mean():+.2f}",
        })
    return rows


def resolve_prefix(arg: str) -> str:
    """Accept the recording prefix, either .npz file, or a glob such as <stamp>_*.npz."""
    import glob
    import os
    for suffix in ("_isaaclab.npz", "_ros.npz", "_*.npz", "*.npz", "_*", "*"):
        if arg.endswith(suffix):
            arg = arg[: -len(suffix)]
            break
    if not os.path.exists(f"{arg}_isaaclab.npz"):
        matches = sorted(glob.glob(f"{arg}*_isaaclab.npz"))
        if not matches:
            sys.exit(f"No recording found for {arg!r} (expected {arg}_isaaclab.npz and {arg}_ros.npz)")
        arg = matches[-1][: -len("_isaaclab.npz")]
    return arg


ROBOTS = (("isaaclab", "Isaac Lab", "tab:blue"), ("ros", "ROS 2", "tab:orange"))


def release_time(d):
    return float(d["release_t"]) if "release_t" in d and np.isfinite(d["release_t"]) else float(d["phys_t"][0])


def estimate_yaw_rate(d):
    """The yaw rate each policy observed: the IMU gyro z (Isaac Lab: from its observation vector,
    which starts with imu_angular_velocity; ROS: the published IMU at the control step's time)."""
    if "ctrl_obs" in d:
        return d["ctrl_obs"][:, 2]
    return np.interp(d["ctrl_t"], d["phys_t"], d["phys_imu_gyro"][:, 2])


def plot(prefix, save, show):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {name: load(prefix, name) for name, _, _ in ROBOTS}
    t0 = release_time(data["isaaclab"])
    fig, (ax_v, ax_w, ax_lean) = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    fig.suptitle(f"Isaac Lab vs. ROS 2 deployment: {prefix.split('/')[-1]}  (t = 0 at release)")

    # command (identical for both robots: same /cmd_vel); from the Isaac Lab robot's control steps
    a = data["isaaclab"]
    ct = a["ctrl_t"] - t0
    ax_v.plot(ct, a["ctrl_command"][:, 0], "k--", lw=1.2, label="command")
    ax_w.plot(ct, a["ctrl_command"][:, 2], "k--", lw=1.2, label="command")

    for name, label, color in ROBOTS:
        d = data[name]
        pt = d["phys_t"] - t0
        ct = d["ctrl_t"] - t0
        ax_v.plot(pt, d["phys_lin_vel_b"][:, 0], color=color, lw=1.0, label=f"{label} truth")
        ax_v.plot(ct, d["ctrl_est_v_x"], color=color, lw=1.0, ls=":", label=f"{label} estimate (v_x)")
        ax_w.plot(pt, d["phys_ang_vel_b"][:, 2], color=color, lw=1.0, label=f"{label} truth")
        ax_w.plot(ct, estimate_yaw_rate(d), color=color, lw=1.0, ls=":", label=f"{label} estimate (IMU)")
        ax_lean.plot(pt, d["phys_lean"], color=color, lw=1.0, label=f"{label} truth")
        if "ctrl_est_lean" in d:
            ax_lean.plot(ct, d["ctrl_est_lean"], color=color, lw=1.0, ls=":", label=f"{label} IMU")
        for i, tf in enumerate(np.atleast_1d(d["falls"]) - t0):
            for ax in (ax_v, ax_w, ax_lean):
                ax.axvline(tf, color=color, alpha=0.5, lw=1.5, label=f"{label} respawn" if (i == 0 and ax is ax_v) else None)

    ax_v.set_ylabel("forward speed [m/s]")
    ax_w.set_ylabel("yaw rate [rad/s]")
    ax_lean.set_ylabel("lean [deg] (+ forward)")
    ax_lean.set_xlabel("time since release [s]")
    for ax in (ax_v, ax_w, ax_lean):
        ax.grid(True, alpha=0.4)
        ax.legend(loc="upper left", fontsize="small", ncol=3)
    ax_lean.set_xlim(left=0.0)
    fig.tight_layout()
    fig.savefig(save, dpi=120)
    print(f"saved {save}")
    if show:
        plt.show()


def print_table(prefix):
    for name, label in (("isaaclab", "Isaac Lab (gym env)"), ("ros", "ROS 2 deployment")):
        d = load(prefix, name)
        t0 = float(d["release_t"]) if "release_t" in d and np.isfinite(d["release_t"]) else 0.0
        print(f"\n== {label}: released at {t0:.1f} s sim; falls at {np.round(d['falls'] - t0, 1).tolist()} s after release")
        print(f"{'window':12s} {'command':16s} {'lean':>6s} {'|lean|p95':>9s} {'tilt err':>8s} {'chatter':>8s} "
              f"{'slip':>6s} {'v err':>6s} {'yaw err':>7s}")
        for r in metrics(d):
            print(f"{r['window']:12s} {r['cmd']:16s} {r['lean']:6.1f} {r['lean_p95']:9.1f} {r['tilt_err']:8.2f} "
                  f"{r['chatter']:8.2f} {r['slip']:6.3f} {r['v_err']:6.3f} {r['w_err']:7.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", help="recording prefix, either .npz file, a <stamp>_*.npz glob, or a directory")
    parser.add_argument("--table", action="store_true", help="also print the per-window metrics table")
    parser.add_argument("--save", default=None, help="figure path (default: <recording>_plot.png)")
    parser.add_argument("--no-show", action="store_true", help="only save the figure, don't open a window")
    args = parser.parse_args()
    prefix = resolve_prefix(args.recording)
    if args.table:
        print_table(prefix)
    plot(prefix, args.save or f"{prefix}_plot.png", show=not args.no_show)


if __name__ == "__main__":
    main()
