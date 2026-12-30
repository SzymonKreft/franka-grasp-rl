"""Rewards: what the robot gets points for."""

import torch

from isaaclab.envs import ManagerBasedRLEnv

from isaac_tasks.core import reward

from .env import CUBE_SIZE, HAND, angle_to_cube, cube_from_tcp, hand_axis

GRIPPER = 7  # index of the gripper action and of the first finger joint


def _distance(env, hand) -> torch.Tensor:
    """Distance from the TCP to the cube center [m]. Shape (num_envs,)."""
    return torch.linalg.norm(cube_from_tcp(env, hand), dim=1)


def _is_held(env, hand) -> torch.Tensor:
    """True when the closing fingers are stopped by the cube. Shape (num_envs,)."""
    near = _distance(env, hand) < 0.02
    closing = env.action_manager.action[:, GRIPPER] < 0
    finger = env.scene["robot"].data.joint_pos.torch[:, GRIPPER]
    stopped_on_cube = (finger - CUBE_SIZE / 2).abs() < 0.005
    return near & closing & stopped_on_cube


def _cube_height(env) -> torch.Tensor:
    """Height of the cube above its resting position on the table [m]. Shape (num_envs,)."""
    return env.scene["cube"].data.root_pos_w.torch[:, 2] - CUBE_SIZE / 2


@reward(weight=1.0, hand=HAND)
def reach_cube(env: ManagerBasedRLEnv, hand) -> torch.Tensor:
    """1 at the cube center, close to 0 far away."""
    return 1.0 - torch.tanh(_distance(env, hand) / 0.2)


@reward(weight=1.0, hand=HAND)
def align_hand_to_cube(env: ManagerBasedRLEnv, hand) -> torch.Tensor:
    """1 when the hand points down, parallel to the cube faces, at the cube."""
    down = (-hand_axis(env, hand, (0.0, 0.0, 1.0))[:, 2]).clamp(0.0, 1.0)
    parallel = (1.0 + torch.cos(4 * angle_to_cube(env, hand))) / 2
    near = 1.0 - torch.tanh(_distance(env, hand) / 0.2)
    return down * parallel * near


@reward(weight=3.0, hand=HAND)
def grasp_cube(env: ManagerBasedRLEnv, hand) -> torch.Tensor:
    """1 while the cube is held."""
    return _is_held(env, hand).float()


@reward(weight=10.0, hand=HAND)
def lift_cube(env: ManagerBasedRLEnv, hand) -> torch.Tensor:
    """Grows from 0 on the table to 1 at 20 cm, only while the cube is held."""
    return (_cube_height(env) / 0.2).clamp(0.0, 1.0) * _is_held(env, hand)


@reward(weight=5.0, hand=HAND)
def held_high(env: ManagerBasedRLEnv, hand) -> torch.Tensor:
    """Success: the cube is held more than 10 cm above the table."""
    return (_is_held(env, hand) & (_cube_height(env) > 0.10)).float()
