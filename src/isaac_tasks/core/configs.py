"""BOILERPLATE: klasy bazowe dla EnvCfg i PPOCfg z folderu zadania."""

from importlib import import_module

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg

from .terms import build_rewards


def _task_package(cfg: object) -> str:
    return type(cfg).__module__.rpartition(".")[0]


@configclass
class TaskEnvCfg(ManagerBasedRLEnvCfg):
    """Dolacza nagrody i kary z plikow rewards.py i penalties.py lezacych obok env.py."""

    def __post_init__(self):
        package = _task_package(self)
        self.rewards = build_rewards(import_module(f"{package}.rewards"), import_module(f"{package}.penalties"))
        self.sim.render_interval = self.decimation


@configclass
class TaskPPOCfg(RslRlOnPolicyRunnerCfg):
    """Nazywa folder logow tak jak folder zadania, zeby modele roznych zadan sie nie mieszaly."""

    experiment_name: str = ""

    def __post_init__(self):
        if not self.experiment_name:
            self.experiment_name = _task_package(self).rpartition(".")[2]
