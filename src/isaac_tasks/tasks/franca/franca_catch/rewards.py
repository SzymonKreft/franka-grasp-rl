"""Rewards: what Franka gets points for."""

from .env import HAND, TCP_OFFSET, cube_from_tcp
import torch
from isaaclab.envs import ManagerBasedRLEnv 
from isaac_tasks.core import reward
from isaaclab.utils.math import quat_apply


@reward(weight=1.0, hand=HAND)
def reach_cube(env: ManagerBasedRLEnv, hand):
    distance = torch.linalg.norm(cube_from_tcp(env, hand), dim=1)
    return 1.0 - torch.tanh(distance / 0.2)





