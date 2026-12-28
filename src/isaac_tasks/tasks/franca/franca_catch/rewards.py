"""Moduł odpowiedzialny za to za co Franca dostaje punkty"""


import torch
from isaaclab.envs import ManagerBasedRLEnv 
from isaac_tasks.core import reward

@reward(weight=0.0)
def placeholder(env: ManagerBasedRLEnv):
    return torch.zeros(env.num_envs, device=env.device)


