"""One-dimensional control with an exactly known transition variance."""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class HeteroscedasticLineEnv(gym.Env):
    """Steer a point towards zero under state-dependent process noise.

    The next position is 0.8 * x + action + noise. At |x| <= 0.5, noise
    is equally likely to be -0.2 or +0.2. Elsewhere the step is deterministic.
    The reward is minus the squared distance to zero after the step.

    To probe generalization, hold out transitions starting at x > 2 during
    training and evaluate there with reset(options={"position": 3.0}).
    Process variance there is zero regardless of model or training coverage.
    """

    metadata = {"render_modes": []}

    def __init__(self, max_episode_steps: int = 120):
        super().__init__()
        self.max_episode_steps = max_episode_steps
        self.observation_space = gym.spaces.Box(-5.0, 5.0, shape=(1,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        position = (options or {}).get("position")
        if position is None:
            position = self.np_random.uniform(-0.5, 0.5)
        state = np.array([position], dtype=np.float32)
        if not self.observation_space.contains(state):
            raise ValueError("position must be in [-5, 5]")
        self.state = state
        self.steps = 0
        return self.state.copy(), {}

    def step(self, action):
        x = self.state.item()
        a = float(np.clip(action[0], -1.0, 1.0))
        std = 0.2 if abs(x) <= 0.5 else 0.0
        noise = self.np_random.choice([-std, std]) if std else 0.0
        self.state[0] = 0.8 * x + a + noise
        self.steps += 1
        reward = -(self.state.item() ** 2)
        truncated = self.steps >= self.max_episode_steps
        return self.state.copy(), reward, False, truncated, {"noise_variance": std**2}
