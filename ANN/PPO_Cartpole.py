import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from stable_baselines3.common.buffers import RolloutBuffer


EPS = 1e-6


def init_linear_layer(linear_layer, gain=np.sqrt(2.0)):
    nn.init.orthogonal_(linear_layer.weight, gain)
    nn.init.zeros_(linear_layer.bias)


class CriticModel(nn.Module):
    def __init__(self, observation_shape, hidden_dim=256):
        super().__init__()
        self.value_head = nn.Linear(in_features=hidden_dim, out_features=1)
        self.network = nn.Sequential(
            nn.Linear(in_features=observation_shape, out_features=hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.network:
            if isinstance(module, nn.Linear):
                init_linear_layer(module, gain=np.sqrt(2.0))
        init_linear_layer(self.value_head, gain=1.0)

    def forward(self, state):
        features = self.network(state)
        return self.value_head(features)


class ActorModel(nn.Module):
    def __init__(self, observation_shape, action_shape, hidden_dim=256):
        super().__init__()
        self.action_shape = action_shape
        self.backbone = nn.Sequential(
            nn.Linear(in_features=observation_shape, out_features=hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.logits_head = nn.Linear(in_features=hidden_dim, out_features=action_shape)
        self._init_weights()

    def _init_weights(self):
        for module in self.backbone:
            if isinstance(module, nn.Linear):
                init_linear_layer(module, gain=np.sqrt(2.0))
        init_linear_layer(self.logits_head, gain=0.01)

    def forward(self, state):
        features = self.backbone(state)
        return self.logits_head(features)


class PPOAgent:
    def __init__(self):
        self.num_envs = 8
        self.env_name = "CartPole-v1"

        self.envs = gym.vector.SyncVectorEnv(
            self.make_env_list(self.num_envs),
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
        self.envs = gym.wrappers.vector.RecordEpisodeStatistics(self.envs)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.learning_rate = 2.5e-4
        self.max_grad_norm = 1.0
        self.total_training_step = 100_000
        self.rollout_steps = 128
        self.ppo_epochs = 4
        self.minibatch_size = 256
        self.clip_coef = 0.2
        self.value_coef = 0.5
        self.entropy_coef = 0.01
        self.target_kl = 0.03
        self.normalize_advantages = True
        self.anneal_learning_rate = True

        self.single_observation_space_size = self.envs.single_observation_space.shape[0]
        self.single_action_space_size = self.envs.single_action_space.n

        self.actor_net = ActorModel(
            self.single_observation_space_size,
            self.single_action_space_size,
        ).to(self.device)

        self.critic_net = CriticModel(
            self.single_observation_space_size,
        ).to(self.device)

        self.optimizer = optim.AdamW(
            list(self.actor_net.parameters()) + list(self.critic_net.parameters()),
            lr=self.learning_rate,
        )

    # ===== ENV =====
    def make_env(self):
        def thunk():
            env = gym.make(self.env_name)
            return env

        return thunk

    def make_env_list(self, n):
        return [self.make_env() for _ in range(n)]

    # ===== ACTION HELPERS =====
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

    def get_final_obs(self, infos):
        if "final_obs" in infos:
            return infos["final_obs"], infos.get("_final_obs", np.zeros(self.num_envs, dtype=bool))
        if "final_observation" in infos:
            return infos["final_observation"], infos.get("_final_observation", np.zeros(self.num_envs, dtype=bool))
        return None, np.zeros(self.num_envs, dtype=bool)

    def get_policy_dist(self, obs_tensor):
        logits = self.actor_net(obs_tensor)
        return Categorical(logits=logits)

    def sample_action_and_value(self, obs_tensor):
        dist = self.get_policy_dist(obs_tensor)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        value = self.critic_net(obs_tensor).squeeze(-1)
        return action, log_prob, entropy, value

    def evaluate_actions(self, obs_tensor, action_tensor):
        dist = self.get_policy_dist(obs_tensor)
        log_prob = dist.log_prob(action_tensor)
        entropy = dist.entropy()
        value = self.critic_net(obs_tensor).squeeze(-1)
        return log_prob, entropy, value

    def select_action(self, obs, deterministic=False):
        obs_tensor = torch.from_numpy(obs).float().to(self.device)

        with torch.no_grad():
            if deterministic:
                logits = self.actor_net(obs_tensor)
                action_tensor = logits.argmax(dim=-1)
            else:
                action_tensor, _, _, _ = self.sample_action_and_value(obs_tensor)

        return action_tensor.cpu().numpy()

    def update_learning_rate(self, update, total_updates):
        if not self.anneal_learning_rate:
            return

        frac = 1.0 - (update / max(total_updates - 1, 1))
        current_lr = self.learning_rate * frac
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = current_lr

    # ===== ROLLOUT =====
    def collect_rollout(self, obs):
        rollout_buffer = RolloutBuffer(
            buffer_size=self.rollout_steps,
            observation_space=self.envs.single_observation_space,
            action_space=self.envs.single_action_space,
            device=self.device,
            gae_lambda=self.gae_lambda,
            gamma=self.gamma,
            n_envs=self.num_envs,
        )

        episode_returns = []
        episode_starts = np.ones(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)

        for step in range(self.rollout_steps):
            obs_tensor = torch.from_numpy(obs).float().to(self.device)
            with torch.no_grad():
                action_tensor, log_prob_tensor, _, value_tensor = self.sample_action_and_value(obs_tensor)

            action = action_tensor.cpu().numpy()
            next_obs, rewards, terminateds, truncateds, infos = self.envs.step(action)
            dones = np.logical_or(terminateds, truncateds)
            rewards = rewards.astype(np.float32, copy=True)
            final_obs, final_mask = self.get_final_obs(infos)

            for env_idx in range(self.num_envs):
                if truncateds[env_idx] and not terminateds[env_idx] and final_mask[env_idx] and final_obs[env_idx] is not None:
                    final_obs_tensor = torch.as_tensor(final_obs[env_idx], dtype=torch.float32, device=self.device).unsqueeze(0)
                    with torch.no_grad():
                        terminal_value = self.critic_net(final_obs_tensor).squeeze(-1).item()
                    rewards[env_idx] += self.gamma * terminal_value

            rollout_buffer.add(
                obs=obs,
                action=action,
                reward=rewards,
                episode_start=episode_starts,
                value=value_tensor,
                log_prob=log_prob_tensor,
            )

            if "episode" in infos and "_episode" in infos:
                for env_idx in range(self.num_envs):
                    if infos["_episode"][env_idx]:
                        episode_returns.append(float(infos["episode"]["r"][env_idx]))

            obs = next_obs
            episode_starts = dones.astype(np.float32)

        real_next_obs = self.get_real_next_obs(obs, infos)
        next_obs_tensor = torch.from_numpy(real_next_obs).float().to(self.device)
        with torch.no_grad():
            last_values = self.critic_net(next_obs_tensor).squeeze(-1)

        rollout_buffer.compute_returns_and_advantage(last_values=last_values, dones=dones)
        return obs, episode_returns, rollout_buffer

    # ===== OPTIMIZE =====
    def optimize(self, rollout_buffer):
        if self.normalize_advantages:
            rollout_buffer.advantages = (
                rollout_buffer.advantages - rollout_buffer.advantages.mean()
            ) / (rollout_buffer.advantages.std() + EPS)

        actor_loss_value = 0.0
        critic_loss_value = 0.0
        entropy_value = 0.0
        approx_kl_value = 0.0

        for _ in range(self.ppo_epochs):
            for batch in rollout_buffer.get(self.minibatch_size):
                mb_obs = batch.observations.float()
                mb_actions = batch.actions.long().flatten()
                mb_old_log_probs = batch.old_log_prob
                mb_old_values = batch.old_values
                mb_advantages = batch.advantages
                mb_returns = batch.returns

                new_log_probs, entropy, new_values = self.evaluate_actions(mb_obs, mb_actions)
                log_ratio = new_log_probs - mb_old_log_probs
                ratio = log_ratio.exp()

                unclipped_policy_loss = -mb_advantages * ratio
                clipped_policy_loss = -mb_advantages * torch.clamp(
                    ratio,
                    1.0 - self.clip_coef,
                    1.0 + self.clip_coef,
                )
                actor_loss = torch.max(unclipped_policy_loss, clipped_policy_loss).mean()

                value_delta = new_values - mb_old_values
                clipped_values = mb_old_values + value_delta.clamp(-self.clip_coef, self.clip_coef)
                value_loss_unclipped = (new_values - mb_returns).pow(2)
                value_loss_clipped = (clipped_values - mb_returns).pow(2)
                critic_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

                entropy_bonus = entropy.mean()
                loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * entropy_bonus

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor_net.parameters()) + list(self.critic_net.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().abs()

                actor_loss_value = actor_loss.item()
                critic_loss_value = critic_loss.item()
                entropy_value = entropy_bonus.item()
                approx_kl_value = approx_kl.item()

                if approx_kl_value > self.target_kl:
                    return actor_loss_value, critic_loss_value, entropy_value, approx_kl_value

        return actor_loss_value, critic_loss_value, entropy_value, approx_kl_value

    # ===== TRAIN =====
    def train(self):
        self.actor_net.train()
        self.critic_net.train()

        obs, _ = self.envs.reset()
        episode_count = 0
        global_step = 0
        total_updates = self.total_training_step // (self.rollout_steps * self.num_envs)

        for update in range(total_updates):
            self.update_learning_rate(update, total_updates)

            obs, episode_returns, rollout_buffer = self.collect_rollout(obs)

            actor_loss, critic_loss, entropy, approx_kl = self.optimize(rollout_buffer)

            global_step += self.rollout_steps * self.num_envs

            for episode_return in episode_returns:
                episode_count += 1
                print(
                    f"Step={global_step} | Update={update + 1} | Episode={episode_count} | "
                    f"Return={episode_return:.2f}"
                )

            print(
                f"Update={update + 1}/{total_updates} | Step={global_step} | "
                f"ActorLoss={actor_loss:.4f} | CriticLoss={critic_loss:.4f} | "
                f"Entropy={entropy:.4f} | KL={approx_kl:.6f} | "
                f"LR={self.optimizer.param_groups[0]['lr']:.7f}"
            )

    # ===== TEST =====
    def make_eval_env(self):
        env = gym.make(self.env_name)
        return env

    def test(self):
        self.actor_net.eval()
        self.critic_net.eval()
        env = self.make_eval_env()
        obs, _ = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action = self.select_action(obs[np.newaxis, :], deterministic=True)[0]
            obs, reward, terminated, truncated, _ = env.step(int(action))
            total_reward += reward
            done = terminated or truncated

        print(f"Test Reward: {total_reward}")
        env.close()

    # ===== SAVE / LOAD =====
    def save_model(self, path="ppo_cartpole.pth"):
        checkpoint = {
            "actor_net": self.actor_net.state_dict(),
            "critic_net": self.critic_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        torch.save(checkpoint, path)

    def load_model(self, path="ppo_cartpole.pth"):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_net.load_state_dict(checkpoint["actor_net"])
        self.critic_net.load_state_dict(checkpoint["critic_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.actor_net.to(self.device)
        self.critic_net.to(self.device)
        self.actor_net.eval()
        self.critic_net.eval()


def main():
    agent = PPOAgent()
    # agent.train()
    # agent.save_model()

    agent.load_model()
    agent.test()


if __name__ == "__main__":
    main()
