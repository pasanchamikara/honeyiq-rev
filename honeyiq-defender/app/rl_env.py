"""
HoneyIQ Gymnasium environment.

State:  feature vector (NUM_FEATURES,) representing the current session
Action: 0=block, 1=troll, 2=log
Reward: based on how well the action matches the session's threat level
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Any

from .features import NUM_FEATURES, NUM_ACTIONS, ACTIONS, THREAT_LEVEL, IDX_TO_CATEGORY


# Reward table: reward[threat_level][action]
# threat_level 0=none → log is best (don't waste resources blocking)
# threat_level 1=low  → log is best
# threat_level 2=med  → troll is best (gather intel, slow them down)
# threat_level 3=high → block is best
# threat_level 4=crit → block is best
_REWARD_TABLE = {
    0: {"block": -1.0, "troll": -0.5, "log": 1.0},
    1: {"block": -0.5, "troll":  0.0, "log": 1.0},
    2: {"block":  0.0, "troll":  1.0, "log": 0.5},
    3: {"block":  1.0, "troll":  0.5, "log": -0.5},
    4: {"block":  1.0, "troll":  0.0, "log": -1.0},
}


class HoneypotEnv(gym.Env):
    """
    A Gymnasium environment wrapping the honeypot session classification task.

    Each episode is a single attacker session. The agent must pick the
    best response (block / troll / log) given the session feature vector.

    reset() draws a new session from the provided dataset.
    step(action) returns the reward for that action.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        sessions: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        render_mode: Optional[str] = None,
    ):
        """
        Args:
            sessions: (N, NUM_FEATURES) float32 array of session feature vectors.
            labels:   (N,) int array of UNSW-NB15 category indices.
            render_mode: optional 'human' for console output.
        """
        super().__init__()
        self.sessions = sessions
        self.labels = labels
        self.render_mode = render_mode
        self._current_features: Optional[np.ndarray] = None
        self._current_threat: int = 0

        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(NUM_FEATURES,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self._rng = np.random.default_rng()

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if self.sessions is not None and len(self.sessions) > 0:
            idx = self._rng.integers(0, len(self.sessions))
            self._current_features = self.sessions[idx].astype(np.float32)
            cat_idx = int(self.labels[idx])
            self._current_threat = THREAT_LEVEL[IDX_TO_CATEGORY[cat_idx]]
        else:
            # Random noise session for untrained / standalone use
            self._current_features = self._rng.standard_normal(NUM_FEATURES).astype(np.float32)
            self._current_threat = 0

        info = {"threat_level": self._current_threat}
        return self._current_features.copy(), info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        assert self._current_features is not None, "Must call reset() first"
        action_name = ACTIONS[int(action)]
        reward = _REWARD_TABLE[self._current_threat][action_name]

        if self.render_mode == "human":
            self.render()
            print(f"  action={action_name}  reward={reward:+.1f}")

        # Each episode is one session; always terminates after one step
        terminated = True
        truncated = False
        info = {
            "threat_level": self._current_threat,
            "action": action_name,
            "reward": reward,
        }
        obs = self._current_features.copy()
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            print(f"[HoneypotEnv] threat_level={self._current_threat}  "
                  f"features[:5]={self._current_features[:5]}")

    def optimal_action(self) -> int:
        """Return the action with the highest reward for the current threat level."""
        rewards = _REWARD_TABLE[self._current_threat]
        return max(range(NUM_ACTIONS), key=lambda a: rewards[ACTIONS[a]])
