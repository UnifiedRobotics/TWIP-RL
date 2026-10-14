from isaaclab.envs import mdp

def set_curr_param(env, env_ids, old_value, value, start_step, end_step=None):
    """Set the parameter to `value` while start_step <= env step < end_step (no end if None).

    Give consecutive stages of the same parameter non-overlapping windows; otherwise every term
    whose window has started rewrites it on each reset, and the last one defined wins.
    """

    if env.common_step_counter >= start_step and (end_step is None or env.common_step_counter < end_step):
        return value

    return mdp.modify_term_cfg.NO_CHANGE