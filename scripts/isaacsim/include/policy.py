# SPDX-License-Identifier: BSD-3-Clause

"""Loads a trained Twip skrl PPO checkpoint and runs policy inference, without gym, skrl's
Runner/Agent, or an Isaac Lab env.

Reads the network architecture from skrl_ppo_cfg.yaml, builds the shared policy/value model
via skrl.utils.model_instantiators.torch.shared_model, and loads weights directly from the
checkpoint's "policy" and "observation_preprocessor" state dicts.
"""

import glob
import os

import torch
import yaml
from gymnasium.spaces import Box


def _latest_checkpoint(logs_root: str) -> str:
    """Returns the newest run directory's checkpoint: best_agent.pt if present, else the
    highest-numbered agent_*.pt.
    """
    run_dirs = sorted(glob.glob(os.path.join(logs_root, "*_ppo_torch")))
    if not run_dirs:
        raise FileNotFoundError(f"No skrl run directories found under {logs_root}")
    run_dir = run_dirs[-1]
    best = os.path.join(run_dir, "checkpoints", "best_agent.pt")
    if os.path.isfile(best):
        return best
    candidates = sorted(
        glob.glob(os.path.join(run_dir, "checkpoints", "agent_*.pt")),
        key=lambda p: int("".join(filter(str.isdigit, os.path.basename(p)))),
    )
    if not candidates:
        raise FileNotFoundError(f"No checkpoints found under {run_dir}/checkpoints")
    return candidates[-1]


class TwipPolicy:
    def __init__(
        self,
        agent_cfg_path: str,
        checkpoint: str | None,
        logs_root: str,
        obs_dim: int = 17,
        action_dim: int = 2,
        device: str = "cpu",
    ):
        from skrl.resources.preprocessors.torch import RunningStandardScaler
        from skrl.utils.model_instantiators.torch import shared_model

        with open(agent_cfg_path) as f:
            agent_cfg = yaml.safe_load(f)
        models_cfg = agent_cfg["models"]
        policy_params = {k: v for k, v in models_cfg["policy"].items() if k != "class"}
        value_params = {k: v for k, v in models_cfg["value"].items() if k != "class"}

        checkpoint_path = checkpoint or _latest_checkpoint(logs_root)
        print(f"[INFO] Loading policy checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

        obs_space = Box(low=-float("inf"), high=float("inf"), shape=(obs_dim,))
        action_space = Box(low=-1.0, high=1.0, shape=(action_dim,))

        self._model = shared_model(
            observation_space=obs_space,
            action_space=action_space,
            device=device,
            structure=["GaussianMixin", "DeterministicMixin"],
            roles=["policy", "value"],
            parameters=[policy_params, value_params],
        )
        self._model.load_state_dict(ckpt["policy"])
        self._model.eval()

        self._obs_preprocessor = RunningStandardScaler(size=obs_dim, device=device)
        self._obs_preprocessor.load_state_dict(ckpt["observation_preprocessor"])
        self._obs_preprocessor.eval()

        self._device = device

    @torch.inference_mode()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: shape (1, obs_dim) raw observation. Returns shape (1, action_dim) deterministic
        (mean) action.
        """
        normalized = self._obs_preprocessor(obs, train=False)
        actions, outputs = self._model.act({"observations": normalized, "states": None}, role="policy")
        return outputs.get("mean_actions", actions)
