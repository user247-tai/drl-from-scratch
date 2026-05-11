import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from torch.nn.functional import log_softmax
from stable_baselines3.common.buffers import ReplayBuffer


def init_linear_layer(linear_layer, final_layer=False):
    if final_layer:
        nn.init.uniform_(linear_layer.weight, -1e-3, 1e-3)
        nn.init.uniform_(linear_layer.bias, -1e-3, 1e-3)
    else:
        nn.init.xavier_uniform_(linear_layer.weight)
        nn.init.zeros_(linear_layer.bias)


class CriticModel(nn.Module):
    def __init__(self, observation_shape, action_shape, hidden_dim=256):
        super().__init__()
        self.input_shape = observation_shape
        self.action_shape = action_shape
        self.network = nn.Sequential(
            nn.Linear(in_features=self.input_shape, out_features=hidden_dim),
            # nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=hidden_dim),
            # nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=action_shape),
        )
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            init_linear_layer(module, final_layer=module.out_features == self.action_shape)

    def forward(self, state):
        return self.network(state)


class ActorModel(nn.Module):
    def __init__(self, observation_shape, action_shape, hidden_dim=256):
        super().__init__()
        self.action_shape = action_shape
        self.network = nn.Sequential(
            nn.Linear(in_features=observation_shape, out_features=hidden_dim),
            # nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=hidden_dim),
            # nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=action_shape)
        )
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            init_linear_layer(module, final_layer=module.out_features == self.action_shape)

    def forward(self, state):
        return self.network(state)


class SACAgent:
    def __init__(self):
        self.num_envs = 10
        self.env_name = "CartPole-v1"

        self.envs = gym.vector.SyncVectorEnv(
            self.make_env_list(self.num_envs),
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
        self.envs = gym.wrappers.vector.RecordEpisodeStatistics(self.envs)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.buffer_size = 100_000
        self.gamma = 0.99
        self.batch_size = 512
        self.tau = 0.005
        self.total_training_step = 50_000
        self.begin_training_step = 5_000
        self.learning_rate = 3e-4
        self.max_grad_norm = 1.0
        self.updates_per_step = 1
        self.total_it = 0

        self.single_observation_space_size = self.envs.single_observation_space.shape[0]
        self.single_action_space_size = self.envs.single_action_space.n

        self.memory = ReplayBuffer(
            buffer_size=self.buffer_size,
            observation_space=self.envs.single_observation_space,
            action_space=self.envs.single_action_space,
            n_envs=self.num_envs,
            optimize_memory_usage=True,
            handle_timeout_termination=False,
            device=self.device,
        )

        self.actor_net = ActorModel(
            self.single_observation_space_size,
            self.single_action_space_size,
        ).to(self.device)

        self.critic_net1 = CriticModel(
            self.single_observation_space_size,
            self.single_action_space_size,
        ).to(self.device)

        self.critic_net2 = CriticModel(
            self.single_observation_space_size,
            self.single_action_space_size,
        ).to(self.device)

        self.target_critic_net1 = CriticModel(
            self.single_observation_space_size,
            self.single_action_space_size,
        ).to(self.device)

        self.target_critic_net2 = CriticModel(
            self.single_observation_space_size,
            self.single_action_space_size,
        ).to(self.device)

        self.target_critic_net1.load_state_dict(self.critic_net1.state_dict())
        self.target_critic_net2.load_state_dict(self.critic_net2.state_dict())

        self.actor_optimizer = optim.AdamW(self.actor_net.parameters(), lr=self.learning_rate)
        self.critic_optimizer = optim.AdamW(
            list(self.critic_net1.parameters()) + list(self.critic_net2.parameters()),
            lr=self.learning_rate,
        )

        self.target_entropy_factor = 0.1
        self.target_entropy = self.target_entropy_factor * np.log(self.single_action_space_size)
        self.log_alpha = torch.zeros(1, device=self.device, requires_grad=True)
        self.alpha_optimizer = optim.AdamW([self.log_alpha], lr=self.learning_rate)
        self.loss_fn = nn.MSELoss()

    @property
    def alpha(self):
        return self.log_alpha.exp()

    # ===== ENV =====
    def make_env(self):
        def thunk():
            env = gym.make(self.env_name)
            return env

        return thunk

    def make_env_list(self, n):
        return [self.make_env() for _ in range(n)]

    # ===== ACTION HELPERS =====
    def get_action(self, obs_tensor, deterministic=False):
        logits = self.actor_net(obs_tensor)
        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            dist = Categorical(logits=logits)
            action = dist.sample()
        return action
    
    def get_probs(self, obs_tensor):
        logits = self.actor_net(obs_tensor)
        dist = Categorical(logits=logits)
        log_probs = log_softmax(logits, dim=1)
        return log_probs, dist.probs

    def select_action(self, obs, deterministic=False):
        obs_tensor = torch.from_numpy(obs).float().to(self.device)

        with torch.no_grad():
            action_tensor = self.get_action(obs_tensor, deterministic)

        return action_tensor.cpu().numpy()

    def get_real_next_obs(self, next_obs, infos):
        real_next_obs = np.array(next_obs, copy=True)

        if "final_obs" in infos:
            final_obs = infos["final_obs"]
            final_mask = infos.get("_final_obs", np.zeros(self.num_envs, dtype=bool))
        elif "final_observation" in infos:
            final_obs = infos["final_observation"]
            final_mask = infos.get("_final_observation", np.zeros(self.num_envs, dtype=bool))
        else:
            return real_next_obs

        for i in range(self.num_envs):
            if final_mask[i] and final_obs[i] is not None:
                real_next_obs[i] = final_obs[i]

        return real_next_obs

    def soft_update(self, target_net, source_net):
        for target_param, param in zip(target_net.parameters(), source_net.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

    # ===== OPTIMIZE =====
    def optimize(self):
        total_stored_transitions = self.memory.size() * self.num_envs
        if total_stored_transitions < max(self.batch_size, self.begin_training_step):
            return

        for _ in range(self.updates_per_step):
            batch = self.memory.sample(self.batch_size)

            state_batch = batch.observations.float().to(self.device)
            next_state_batch = batch.next_observations.float().to(self.device)
            action_batch = batch.actions.long().to(self.device)
            reward_batch = batch.rewards.flatten().float().to(self.device)
            done_batch = batch.dones.flatten().float().to(self.device)

            with torch.no_grad():
                next_log_prob_batch, next_prob_batch = self.get_probs(next_state_batch)
                next_q1 = self.target_critic_net1(next_state_batch).squeeze(-1)
                next_q2 = self.target_critic_net2(next_state_batch).squeeze(-1)
                next_q = next_prob_batch * (torch.min(next_q1, next_q2) - self.alpha.detach() * next_log_prob_batch.squeeze(-1))
                next_q = next_q.sum(axis=-1)
                td_target = reward_batch + self.gamma * next_q * (1.0 - done_batch)

            current_q1 = self.critic_net1(state_batch).gather(1, action_batch).squeeze(-1)
            current_q2 = self.critic_net2(state_batch).gather(1, action_batch).squeeze(-1)

            critic_loss1 = self.loss_fn(current_q1, td_target)
            critic_loss2 = self.loss_fn(current_q2, td_target)
            critic_loss = critic_loss1 + critic_loss2

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic_net1.parameters(), self.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.critic_net2.parameters(), self.max_grad_norm)
            self.critic_optimizer.step()

            log_prob_batch, prob_batch = self.get_probs(state_batch)
            q1_pi = self.critic_net1(state_batch)
            q2_pi = self.critic_net2(state_batch)
            min_q_pi = torch.min(q1_pi, q2_pi)

            actor_loss = (prob_batch * (self.alpha.detach() * log_prob_batch - min_q_pi)).sum(dim=1).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor_net.parameters(), self.max_grad_norm)
            self.actor_optimizer.step()

            current_entropy = -(prob_batch * log_prob_batch).sum(dim=1).detach()
            alpha_loss = (self.log_alpha * (current_entropy - self.target_entropy)).mean()

            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

            self.soft_update(self.target_critic_net1, self.critic_net1)
            self.soft_update(self.target_critic_net2, self.critic_net2)

            self.total_it += 1

    # ===== TRAIN =====
    def train(self):
        self.actor_net.train()
        self.critic_net1.train()
        self.critic_net2.train()

        obs, _ = self.envs.reset()
        episode_count = 0

        for step in range(self.total_training_step):
            if step < self.begin_training_step:
                action = self.envs.action_space.sample()
            else:
                action = self.select_action(obs, deterministic=False)

            next_obs, rewards, terminateds, truncateds, infos = self.envs.step(action)
            real_next_obs = self.get_real_next_obs(next_obs, infos)

            self.memory.add(
                obs=obs,
                next_obs=real_next_obs,
                action=action,
                reward=rewards,
                done=terminateds,
                infos=infos,
            )

            self.optimize()
            obs = next_obs

            if "episode" in infos and "_episode" in infos:
                for i in range(self.num_envs):
                    if infos["_episode"][i]:
                        episode_count += 1
                        print(
                            f"Step={step} | Update={self.total_it} | Episode={episode_count} | "
                            f"Return={infos['episode']['r'][i]:.2f} | Alpha={self.alpha.item():.4f}"
                        )

    # ===== TEST =====
    def make_eval_env(self):
        env = gym.make(self.env_name, render_mode="human")
        return env

    def test(self):
        self.actor_net.eval()
        env = self.make_eval_env()
        obs, _ = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action = self.select_action(obs[np.newaxis, :], deterministic=True)[0]
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated

        print(f"Test Reward: {total_reward}")
        env.close()

    # ===== SAVE / LOAD =====
    def save_model(self, path="sac_cartpole.pth"):
        checkpoint = {
            "actor_net": self.actor_net.state_dict(),
            "critic_net1": self.critic_net1.state_dict(),
            "critic_net2": self.critic_net2.state_dict(),
            "target_critic_net1": self.target_critic_net1.state_dict(),
            "target_critic_net2": self.target_critic_net2.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
        }
        torch.save(checkpoint, path)

    def load_model(self, path="sac_cartpole.pth"):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_net.load_state_dict(checkpoint["actor_net"])
        self.critic_net1.load_state_dict(checkpoint["critic_net1"])
        self.critic_net2.load_state_dict(checkpoint["critic_net2"])
        self.target_critic_net1.load_state_dict(checkpoint["target_critic_net1"])
        self.target_critic_net2.load_state_dict(checkpoint["target_critic_net2"])
        self.log_alpha.data.copy_(checkpoint["log_alpha"].to(self.device))
        self.actor_net.to(self.device)
        self.critic_net1.to(self.device)
        self.critic_net2.to(self.device)
        self.target_critic_net1.to(self.device)
        self.target_critic_net2.to(self.device)
        self.actor_net.eval()


def main():
    agent = SACAgent()
    agent.train()
    agent.save_model()

    # agent.load_model()
    # agent.test()


if __name__ == "__main__":
    main()
