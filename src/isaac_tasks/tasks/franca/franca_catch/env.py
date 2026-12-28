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
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg
FRANKA = clone(FRANKA_PANDA_CFG)
#loading the model
FRANKA.spawn.variants["Physics"] = "mujoco"

CUBE_SIZE = 0.05
CUBE_MASS = 0.1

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

    policy: PolicyCfg = PolicyCfg()

@configclass
class TerminationsCfg:
    """Class defining terminations
    """
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)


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
    sim: SimulationCfg = SimulationCfg(dt=1/120, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(njmax=300, nconmax=100, integrator="implicitfast"), num_substeps=2))