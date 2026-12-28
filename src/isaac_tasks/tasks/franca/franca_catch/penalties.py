"""A module responsible for distributing penalty"""


import torch
from isaaclab.envs import ManagerBasedRLEnv 
from isaac_tasks.core import penalty

@penalty(weight=0.0)
def placeholder(env: ManagerBasedRLEnv):
    return torch.zeros(env.num_envs, device=env.device)