"""Optional Gymnasium wrapper. Install gymnasium to use it with external RL libraries."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .env import RacingEnv, EnvConfig, OBS_SIZE, ACTION_SIZE


class GymRacingEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self, config=None, render_mode=None):
        super().__init__()
        self.sim = RacingEnv(config or EnvConfig(), render_mode)
        self.render_mode = render_mode
        self.action_space = spaces.Box(-1, 1,
                                       shape=(ACTION_SIZE,), dtype=np.float32)
        self.observation_space = spaces.Box(-1,
                                            1, shape=(OBS_SIZE,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.sim.reset(seed=seed, options=options)

    def step(self, action):
        return self.sim.step(action)

    def render(self):
        return self.sim.render()

    def close(self):
        self.sim.close()
