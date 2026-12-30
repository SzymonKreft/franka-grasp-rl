"""Environment: scene, actions, observations, resets and terminations."""

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import mdp
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import clone, configclass, replace
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG

from isaac_tasks.core.configs import TaskEnvCfg

FRANKA = clone(FRANKA_PANDA_CFG)
FRANKA.spawn.variants["Physics"] = "mujoco"  # required by the Newton backend

CUBE_SIZE = 0.05  # [m]
CUBE_MASS = 0.1  # [kg]
TCP_OFFSET = (0.0, 0.0, 0.107)  # hand frame to the point between the fingertips [m]
HAND = SceneEntityCfg("robot", body_names="panda_hand")


@configclass
class SceneCfg(InteractiveSceneCfg):
    """Franka in front of a table with a cube. The table top is at z = 0."""

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2500.0),
    )
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.9, 1.3, 1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, -0.5)),
    )
    robot: ArticulationCfg = replace(FRANKA, prim_path="{ENV_REGEX_NS}/Robot")
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=CUBE_MASS),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, CUBE_SIZE / 2)),
    )


def hand_axis(env, hand: SceneEntityCfg, axis: tuple[float, float, float]) -> torch.Tensor:
    """Vector given in the hand frame, rotated to the world frame. Shape (num_envs, 3)."""
    hand_quat = env.scene["robot"].data.body_quat_w.torch[:, hand.body_ids[0]]
    vector = torch.tensor(axis, device=env.device).expand(env.num_envs, 3)
    return quat_apply(hand_quat, vector)


def tcp_position(env, hand: SceneEntityCfg) -> torch.Tensor:
    """TCP position relative to the robot base [m]. Shape (num_envs, 3)."""
    robot = env.scene["robot"].data
    hand_pos = robot.body_pos_w.torch[:, hand.body_ids[0]]
    return hand_pos + hand_axis(env, hand, TCP_OFFSET) - robot.root_pos_w.torch


def cube_from_tcp(env, hand: SceneEntityCfg) -> torch.Tensor:
    """Vector from the TCP to the cube center [m]. Shape (num_envs, 3)."""
    cube_pos = env.scene["cube"].data.root_pos_w.torch - env.scene["robot"].data.root_pos_w.torch
    return cube_pos - tcp_position(env, hand)


def cube_yaw(env) -> torch.Tensor:
    """Cube rotation around the vertical axis [rad]. Shape (num_envs,)."""
    _, _, yaw = euler_xyz_from_quat(env.scene["cube"].data.root_quat_w.torch)
    return yaw


def angle_to_cube(env, hand: SceneEntityCfg) -> torch.Tensor:
    """Angle between the cube and the axis along which the fingers open [rad]. Shape (num_envs,)."""
    fingers = hand_axis(env, hand, (0.0, 1.0, 0.0))
    return cube_yaw(env) - torch.atan2(fingers[:, 1], fingers[:, 0])


def cube_orientation(env) -> torch.Tensor:
    """Cube yaw as (sin 4*yaw, cos 4*yaw), identical for poses 90 deg apart. Shape (num_envs, 2)."""
    yaw = cube_yaw(env)
    return torch.stack([torch.sin(4 * yaw), torch.cos(4 * yaw)], dim=1)


@configclass
class ActionsCfg:
    """8 network outputs: 7 arm joints and the gripper."""

    arm = mdp.RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        scale=0.05,  # action 1.0 moves a joint by 0.05 rad per step
    )
    gripper = mdp.BinaryJointPositionActionCfg(  # negative closes, otherwise opens
        asset_name="robot",
        joint_names=["panda_finger_joint1"],
        open_command_expr={"panda_finger_joint1": 0.04},
        close_command_expr={"panda_finger_joint1": 0.0},
    )


@configclass
class ObservationsCfg:
    """34 network inputs."""

    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_pos = ObservationTermCfg(func=mdp.joint_pos_rel)  # 9
        joint_vel = ObservationTermCfg(func=mdp.joint_vel_rel)  # 9
        tcp_pos = ObservationTermCfg(func=tcp_position, params={"hand": HAND})  # 3
        cube_pos = ObservationTermCfg(func=cube_from_tcp, params={"hand": HAND})  # 3
        cube_yaw = ObservationTermCfg(func=cube_orientation)  # 2
        last_action = ObservationTermCfg(func=mdp.last_action)  # 8

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    """Start of an episode: default scene, then a random cube pose."""

    reset_all = EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")
    move_cube = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.2, 0.2), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("cube"),
        },
    )


@configclass
class TerminationsCfg:
    """End of an episode: time limit or the cube falling off the table."""

    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    cube_dropped = TerminationTermCfg(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("cube")},
    )


@configclass
class EnvCfg(TaskEnvCfg):
    """Franka-Grasp environment. The policy runs at 30 Hz, physics at 120 Hz."""

    scene: SceneCfg = SceneCfg(num_envs=2048, env_spacing=2.5)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    episode_length_s: float = 6.0
    decimation: int = 4
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(njmax=300, nconmax=100, integrator="implicitfast"),
            num_substeps=2,
        ),
    )
