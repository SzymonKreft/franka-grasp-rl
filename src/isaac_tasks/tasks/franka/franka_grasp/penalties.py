"""Penalties: what the robot loses points for. @penalty adds the minus sign."""

from isaaclab.envs import mdp

from isaac_tasks.core import penalty

jerks = penalty(weight=0.01)(mdp.action_rate_l2)
fast_joints = penalty(weight=0.0001)(mdp.joint_vel_l2)
