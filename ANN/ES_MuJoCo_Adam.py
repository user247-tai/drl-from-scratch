import multiprocessing
from multiprocessing.pool import Pool
import numpy as np
import gymnasium as gym


class OnlineStandardScaler():
    def __init__(self, num_inputs):
        self.n = 0
        self.mean = np.zeros(num_inputs)
        self.ssd = np.zeros(num_inputs)

    def partial_fit(self, X):
        self.n += 1
        delta = X - self.mean
        self.mean += delta / self.n
        delta2 = X - self.mean
        self.ssd += delta * delta2

    def transform(self, X):
        m = self.mean
        v = (self.ssd / self.n).clip(min=1e-2)
        s = np.sqrt(v)
        return (X - m) / s
    
    
class AdamOptimizer():
    def __init__(self, params, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.m = 0  # first moment
        self.v = 0  # second moment
        self.b1 = beta1
        self.b2 = beta2
        self.eps = eps
        self.t = 1  # time step
        self.params = params

    def update(self, g):
        # new m
        self.m = self.b1 * self.m + (1 - self.b1) * g
        # new v
        self.v = self.b2 * self.v + (1 - self.b2) * g**2
        # bias correction
        m_hat = self.m / (1 - self.b1**self.t)
        v_hat = self.v / (1 - self.b2**self.t)
        # update time step
        self.t += 1
        # update params
        self.params += self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return self.params


class ANN():
    def __init__(self, input_shape, deep_shape, output_shape):
        self.input_shape = input_shape
        self.deep_shape = deep_shape
        self.output_shape = output_shape
        self.init_weights()

    def init_weights(self):
        self.w1 = np.random.randn(self.input_shape, self.deep_shape) / np.sqrt(self.input_shape)
        self.b1 = np.zeros(self.input_shape)
        self.w2 = np.random.rand(self.deep_shape, self.output_shape) / np.sqrt(self.deep_shape)
        self.b2 = np.zeros(self.output_shape)

    def relu(self, x):
        return x * (x > 0)

    def forward(self, x):
        x = self.relu((x @ self.w1) + self.b1) 
        x = np.tanh((x @ self.w2) + self.b2)
        return x

    def update_params(self, params):
        self.w1 = params[: (self.input_shape * self.deep_shape)]
        
        self.b1 = params[(self.input_shape * self.deep_shape) : 
                         (self.input_shape * self.deep_shape + self.deep_shape)]
        
        self.w2 = params[(self.input_shape * self.deep_shape + self.deep_shape) : 
                         (self.input_shape * self.deep_shape + self.deep_shape + self.deep_shape * self.output_shape)]
    
        self.b2 = params[(self.input_shape * self.deep_shape + self.deep_shape + self.deep_shape * self.output_shape):]

    def get_params(self):
        return [self.w1.flatten() + self.b1 + self.w2.flatten() + self.b2]
    

class ESAgent():
    def __init__(self):
        self.env_name = "HumanoidStandup-v5"
        self.env = self.make_env()
        self.env = gym.wrappers.RecordEpisodeStatistics(self.env)

        self.total_training_step = 1_000_000 #5_000_000
        self.sigma = 0.05
        self.learning_rate = 1e-3
        self.population_size = 30
        self.pool_size = 4

        self.single_observation_space_size = self.envs.single_observation_space.shape[0]
        self.deep_size = 128
        self.single_action_space_size = self.envs.single_action_space.shape[0]
        self.action_max = self.envs.single_action_space.high.astype(np.float32)

        self.pool = Pool(self.pool_size)
        self.net = ANN(self.single_observation_space_size, self.deep_size, self.single_action_space_size)
        self.net_params = self.net.get_params()

        self.input_scaler = OnlineStandardScaler(self.single_observation_space_size)

    # ===== ENV =====
    def make_env(self):
        def thunk():
            env = gym.make(self.env_name)
            return env
        return thunk

    def make_env_list(self, n):
        return [self.make_env() for _ in range(n)]
    
    def choose_action(self, obs):
        return self.net.forward(obs)

    def get_return_from_env(self):
        obs, _ = self.env.reset()
        done = False
        episode_return = 0.0
        while not done:
            next_obs, reward, terminated, truncated, info = self.env.step(self.choose_action(obs))
            episode_return += reward
            obs = next_obs 
            done = terminated or truncated
        
        self.env.close()
        return episode_return

    def train(self):
        params = self.net.get_params()
        num_params = len(params)
        optimizer = AdamOptimizer(params, self.learning_rate)

        for t in self.total_training_step:
            eps = np.random.randn(self.population_size, num_params)
            R = self.pool.map(self.get_return_from_env, [params + self.sigma * eps[i] for i in range(self.population_size)])
            R = np.array(R)

            m = R.mean()
            s = R.std()

            if s == 0:
                print("Skipping")
                continue

            R = (R - m) / s
            g = eps.T @ R / (self.population_size * self.sigma)
            params = optimizer.update(g)

            print(f"Iter: {t}, Avg Reward: {m}, Max Reward: {R.max()}")

        return params


    def test(self):
        pass

    def save_model(self):
        pass

    def load_model(self):
        pass


def main():
    agent = ESAgent()
    


if __name__ == "__main__":
    main()