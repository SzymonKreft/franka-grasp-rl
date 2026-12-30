# Franka Grasp RL

A reinforcement learning policy that teaches a Franka arm to find, grasp and lift a cube lying in a random pose. Trained with PPO in Isaac Lab, in about 16 minutes on a single GPU.

![Franka grasping and lifting a cube](docs/media/grasp.gif)

## Results

| | |
|---|---|
| Training | 500 iterations, 2048 parallel robots, 24.6 M steps, 16 min |
| Cube held more than 10 cm above the table | about 82% of episode time, including the approach |
| Success rate over 1000 test episodes | not measured yet |

The 82% is the `held_high` reward from the training logs as a share of its maximum, averaged over the last 20 iterations. The chart below uses the same averaging.

![Reward terms during training](docs/media/training_curves.png)

Grasping appears after about 100 iterations and lifting after about 250. As soon as lifting starts, the alignment reward drops from about 70% to 35% and does not recover: the policy tilts the hand while lifting. The two rewards do not exclude each other, so a vertical hand would score higher. I have not tested why the policy settles on a tilted one.

## How it works

The policy is a small neural network (34 inputs, hidden layers of 256, 128 and 64 neurons, 8 outputs) that runs at 30 Hz.

**Observations (34)**

| Observation | Size |
|---|---|
| Joint positions | 9 |
| Joint velocities | 9 |
| Position of the point between the fingertips (TCP) | 3 |
| Vector from the TCP to the cube | 3 |
| Cube rotation, as sin(4ψ) and cos(4ψ) | 2 |
| Previous action | 8 |

**Actions (8):** a position change for each of the 7 arm joints, and open/close for the gripper.

**Rewards**

| Term | Weight | Pays for |
|---|---|---|
| `reach_cube` | 1 | moving the TCP close to the cube |
| `align_hand_to_cube` | 1 | pointing the hand down, parallel to the cube faces |
| `grasp_cube` | 3 | holding the cube |
| `lift_cube` | 10 | height of the held cube, up to 20 cm |
| `held_high` | 5 | holding the cube more than 10 cm above the table |

Two small penalties discourage jerky actions and fast joints.

## Design decisions

- **Cube symmetry.** A cube looks the same every 90°. Encoding its rotation as sin(4ψ), cos(4ψ) gives the network the same input for poses that need the same grasp.
- **TCP instead of the wrist.** The simulator reports the position of the hand, but the fingertips are about 10 cm further. All distances are measured from the point between the fingertips.
- **Only a held cube counts.** The cube is held when it is within 2 cm of the TCP, the gripper is closing, and the fingers have stopped at the width of the cube. Lifting pays only then, so throwing or pushing the cube earns nothing.
- **Success does not end the episode.** Otherwise the robot could earn more by waiting next to the cube than by finishing the task.

## Known limitation: hitting the table

![The gripper hitting the table](docs/media/table_hit.gif)

The gripper often hits the table while approaching the cube. The reward curves do not show it; I noticed it by watching the policy run. No penalty covers contact with the table, so the policy has no reason to avoid it. On a real robot this could damage the hardware, so it has to be fixed before any transfer from simulation.

## What I learned

- **3D rotations were the hardest part.** Quaternions, roll, pitch and yaw were new to me. I learned to rotate vectors between frames with `quat_apply`, and to read the cube's rotation with `euler_xyz_from_quat`.
- **Symmetry can be built into the observation.** With the 4ψ encoding, the network does not have to discover on its own that a cube looks the same every 90°.
- **What the PPO parameters do**, and which ones are worth changing. I left most of them at their usual values and spent the time on rewards and observations.
- **Good curves are not enough.** The final policy scores well and still hits the table. I only saw that by watching it.

## Run it

Requires an NVIDIA GPU, [uv](https://docs.astral.sh/uv/), [Git LFS](https://git-lfs.com/) and a local checkout of [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (branch `release/3.0.0`). Isaac Sim is not needed. Developed on Windows.

1. Clone Isaac Lab and this repository.
2. Set the relative paths to Isaac Lab in `[tool.uv.sources]` in `pyproject.toml`.
3. Install and run:

```powershell
uv sync

# watch the trained policy
uv run isaaclab play --rl_library rsl_rl --task Franka-Grasp --num_envs 16 --checkpoint models/franka_grasp_v1/model_499.pt --viz newton_gl

# train from scratch
uv run isaaclab train --rl_library rsl_rl --task Franka-Grasp --num_envs 2048

# tests
uv run pytest
```

## Project structure

```
src/isaac_tasks/
├── tasks/franka/franka_grasp/
│   ├── env.py          scene, actions, observations, resets, terminations
│   ├── rewards.py      reward terms
│   ├── penalties.py    penalty terms
│   └── ppo.py          network size and PPO hyperparameters
└── core/               task registration, @reward and @penalty decorators
models/franka_grasp_v1/ trained policy and its full configuration
tests/                  tests of the registration and the decorators
```

## Possible next steps

- Penalize hitting the table and compare both policies: success rate and number of impacts
- Find out why the hand tilts, by training with a higher alignment weight and with higher cube friction

A natural follow-up would be a separate project: the same task on a real SO-ARM101 arm, with a camera instead of the exact cube position. The policy itself would not transfer, because the arm has fewer joints, but the observation and reward design could be reused.

## Credits

Built with [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (Newton physics) and [RSL-RL](https://github.com/leggedrobotics/rsl_rl) (PPO). The project scaffold comes from the Isaac Lab template, and `core/` was written with AI assistance.

The grasping task is my learning project. I used an AI assistant as a tutor, for example code and for code review. Running the training, watching the robot and deciding what to change was my part.
