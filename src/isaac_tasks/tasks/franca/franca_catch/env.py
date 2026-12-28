from isaaclab.utils import configclass
from isaac_tasks.core.configs import TaskEnvCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import clone, configclass, replace
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG
from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, SceneEntityCfg, EventTermCfg
import torch
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply

FRANKA = clone(FRANKA_PANDA_CFG)
#loading the model
FRANKA.spawn.variants["Physics"] = "mujoco"

CUBE_SIZE = 0.05
CUBE_MASS = 0.1
TCP_OFFSET = (0.0, 0.0, 0.107)


@configclass
class SceneCfg(InteractiveSceneCfg):
    """Class defining objects at the envoirment
    """
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.9, 1.3, 1.0),  
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ), init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, -0.5)),
        )
    robot: ArticulationCfg = replace(FRANKA, prim_path="{ENV_REGEX_NS}/Robot")
    ground = AssetBaseCfg(
          prim_path="/World/ground",
          spawn=sim_utils.GroundPlaneCfg(),
          init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)))
    cube = RigidObjectCfg(
          prim_path="{ENV_REGEX_NS}/Cube",
          spawn = sim_utils.CuboidCfg(
               size = (CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
               rigid_props = sim_utils.UsdPhysicsRigidBodyCfg(),
               mass_props = sim_utils.MassCfg(mass=CUBE_MASS),
               collision_props = sim_utils.UsdPhysicsCollisionCfg(),
               visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.1)),
          ),
          init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, CUBE_SIZE / 2)
          )
     )    
     
def tcp_position(env, hand: SceneEntityCfg):
    """TCP position relative to the robot base
    """
    robot = env.scene["robot"].data
    hand_pos = robot.body_pos_w.torch[:, hand.body_ids[0]]
    hand_quat = robot.body_quat_w.torch[:, hand.body_ids[0]]
    offset = torch.tensor(TCP_OFFSET, device=env.device).expand_as(hand_pos)
    return hand_pos + quat_apply(hand_quat, offset) - robot.root_pos_w.torch

def cube_from_tcp(env, hand: SceneEntityCfg):
    """Function generating a vector from TCP to cube"""
    cube_pos = env.scene["cube"].data.root_pos_w.torch - env.scene["robot"].data.root_pos_w.torch
    return cube_pos - tcp_position(env, hand)

def cube_orientation(env):
    """Function that returns yaw of a cube, all multipied right angles sovled as one"""
    _, _, yaw = euler_xyz_from_quat(env.scene["cube"].data.root_quat_w.torch)
    return torch.stack([torch.sin(4 * yaw), torch.cos(4 * yaw)], dim=1)

HAND = SceneEntityCfg("robot", body_names="panda_hand")

@configclass
class ActionsCfg:
    """Class defining robot controls 
    """
    arm = mdp.RelativeJointPositionActionCfg(
        asset_name="robot", 
        joint_names=["panda_joint.*"],
        scale=0.05)

    gripper = mdp.BinaryJointPositionActionCfg(
        asset_name="robot", 
        joint_names=["panda_finger_joint1"],
        
        open_command_expr={"panda_finger_joint1": 0.04},
        close_command_expr={"panda_finger_joint1": 0.0},
        
        )

@configclass
class ObservationsCfg:
    """Class defining observations defining inputs of a neural network 
    """
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_pos = ObservationTermCfg(func=mdp.joint_pos_rel)
        joint_vel = ObservationTermCfg(func=mdp.joint_vel_rel)
        tcp_pos = ObservationTermCfg(func=tcp_position, params={"hand": HAND})
        cube_pos = ObservationTermCfg(func=cube_from_tcp, params={"hand": HAND})
        cube_yaw = ObservationTermCfg(func=cube_orientation)
        last_action = ObservationTermCfg(func=mdp.last_action)

    policy: PolicyCfg = PolicyCfg()

@configclass
class EventsCfg:
    """Set of events happening a the start of the episodes"""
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
    """Class defining terminations
    """
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    cube_dropped = TerminationTermCfg(
        func=mdp.root_height_below_minimum, 
        params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("cube")})

@configclass
class EnvCfg(TaskEnvCfg):
    """Class defining envoirment parameters during training  
    """
    scene: SceneCfg = SceneCfg(num_envs=16, env_spacing=2.5)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()


    episode_length_s: float = 6.0
    decimation: int = 4
    sim: SimulationCfg = SimulationCfg(
        dt=1/120, 
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(njmax=300, nconmax=100, integrator="implicitfast"), 
            num_substeps=2))


    events: EventsCfg = EventsCfg()