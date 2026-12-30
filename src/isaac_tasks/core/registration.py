"""Task registration in Gymnasium."""

import gymnasium as gym


def register_task(task_id: str, package: str) -> None:
    """Register a task from a folder containing env.py (EnvCfg) and ppo.py (PPOCfg)."""
    if task_id in gym.registry:
        other = gym.registry[task_id].kwargs.get("env_cfg_entry_point")
        raise ValueError(f"Task ID '{task_id}' is already used by {other}. Change the ID in {package}/__init__.py.")
    gym.register(
        id=task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{package}.env:EnvCfg",
            "rsl_rl_cfg_entry_point": f"{package}.ppo:PPOCfg",
            "default_agent": "rsl_rl",
        },
    )
