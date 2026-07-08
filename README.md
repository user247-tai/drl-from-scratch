# drl-from-scratch

`drl-from-scratch` is a collection of self-contained deep reinforcement learning experiments implemented in PyTorch and Gymnasium. The goal of the repo is to explore core RL ideas by building the models, training loops, action selection, and optimization logic manually instead of wrapping everything in a high-level RL framework.

The repository is organized around two main families of agents:

- `ANN/` for MLP-based agents on classic control and MuJoCo-style continuous-control tasks
- `CNN/` for convolutional agents on Atari environments

Most files are standalone training scripts. Each one defines its own environment setup, neural network architecture, and training routine. Some scripts also use Stable-Baselines3 utilities such as replay buffers and Atari wrappers, but the agents themselves are written directly in PyTorch.

## What is Included

- Policy-gradient methods such as A2C and PPO
- Value-based methods such as DQN
- Actor-critic methods such as DDPG, TD3, and SAC
- Evolutionary and search-based methods such as ARS and ES
- Feedforward MLP agents for vector observations
- CNN agents for image-based Atari observations

## Repository Layout

- `ANN/A2C_Cartpole.py`
- `ANN/ARS_Cartpole.py`
- `ANN/ARS_MuJoCo.py`
- `ANN/DDPG_Mujoco.py`
- `ANN/DQN_Cartpole.py`
- `ANN/ES_MuJoCo_Adam.py`
- `ANN/PPO_Cartpole.py`
- `ANN/PPO_Mujoco.py`
- `ANN/SAC_Cartpole.py`
- `ANN/SAC_Mujoco.py`
- `ANN/TD3_Mujoco.py`
- `CNN/A2C_Atari.py`
- `CNN/DQN_Atari.py`

## Example Environments

- `CartPole-v1`
- `BreakoutNoFrameskip-v4`
- `Ant-v5`
- `HalfCheetah-v5`
- `HumanoidStandup-v5`

## Notes

- The scripts are intentionally lightweight and easy to read, which makes them useful as study material or starting points for RL experimentation.
- Several implementations include vectorized environments, replay buffers, rollout buffers, and reward/statistics tracking.
- Because each agent is self-contained, there is no single unified training entrypoint.

## License

This repository is released under the terms of the [MIT License](LICENSE).
