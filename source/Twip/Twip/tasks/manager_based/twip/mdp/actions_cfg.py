from __future__ import annotations

import math

from isaaclab.envs.mdp.actions.actions_cfg import JointVelocityActionCfg
from isaaclab.utils.configclass import configclass

# Config-only module: the env cfg is loaded before the simulation app starts, so this must not
# import the action term implementation (which pulls in USD); `class_type` names it as a string.


def seconds_to_steps(seconds: float, dt: float) -> int:
    """Convert a duration into a whole number of steps of length `dt` (nearest step).

    Delays are configured in seconds so they keep their real-time meaning when `sim.dt` changes,
    and converted to physics steps here, which is the resolution the simulator can apply them at.
    """
    return int(round(seconds / dt))


def action_history_length(max_delay_s: float, physics_dt: float, decimation: int) -> int:
    """Number of past actions the policy needs to observe to cover a `max_delay_s` action delay.

    With a delay of k physics steps and `decimation` D, the action acting on the robot when the
    policy decides at step t is a_{t-ceil(k/D)}, and a_{t-1} .. a_{t-ceil(k/D)} are all still
    pending or in effect. Observing exactly those lets the policy infer what it has already
    commanded; at least the last action is always kept.
    """
    max_delay_steps = seconds_to_steps(max_delay_s, physics_dt)
    return max(1, math.ceil(max_delay_steps / decimation))


@configclass
class DelayedJointVelocityActionCfg(JointVelocityActionCfg):
    """Configuration for :class:`~.actions.DelayedJointVelocityAction`."""

    class_type: type | str = "{DIR}.actions:DelayedJointVelocityAction"

    min_delay_s: float = 0.0
    """Minimum action delay [s]. Rounded to whole physics steps."""

    max_delay_s: float = 0.05
    """Maximum action delay [s]. Rounded to whole physics steps."""
