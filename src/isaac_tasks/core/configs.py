"""Base classes for EnvCfg and PPOCfg defined in a task folder."""

from importlib import import_module

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg

from .terms import build_rewards


def _task_package(cfg: object) -> str:
    return type(cfg).__module__.rpartition(".")[0]


@configclass
class TaskEnvCfg(ManagerBasedRLEnvCfg):
    """Adds rewards and penalties from rewards.py and penalties.py next to env.py."""

    def __post_init__(self):
        package = _task_package(self)
        self.rewards = build_rewards(import_module(f"{package}.rewards"), import_module(f"{package}.penalties"))
        self.sim.render_interval = self.decimation


@configclass
class TaskPPOCfg(RslRlOnPolicyRunnerCfg):
    """Names the log folder after the task folder, so models of different tasks stay separate."""

    experiment_name: str = ""

    def __post_init__(self):
        if not self.experiment_name:
            self.experiment_name = _task_package(self).rpartition(".")[2]
