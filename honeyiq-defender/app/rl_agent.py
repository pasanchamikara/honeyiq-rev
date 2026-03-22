"""
DQN-based RL agent for honeypot response decisions.

Policy: QNetwork (PyTorch) trained via experience replay + target network.
Model persistence: models/rl_policy.pt (state_dict)
"""
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from typing import List, Tuple, Optional

from .features import NUM_FEATURES, NUM_ACTIONS, ACTIONS

POLICY_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "rl_policy.pt")


class QNetwork(nn.Module):
    """Q-value network: maps state → Q(s, a) for all actions."""

    def __init__(self, state_dim: int = NUM_FEATURES, action_dim: int = NUM_ACTIONS,
                 hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 10000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    Deep Q-Network agent for honeypot response selection.

    Hyperparameters follow common DQN best practices:
      - Experience replay buffer
      - Separate target network (updated every target_update steps)
      - Epsilon-greedy exploration with linear decay
    """

    def __init__(
        self,
        state_dim: int = NUM_FEATURES,
        action_dim: int = NUM_ACTIONS,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: int = 5000,
        buffer_size: int = 10000,
        batch_size: int = 64,
        target_update: int = 200,
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.steps = 0

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------
    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-greedy action selection."""
        self.epsilon = self.epsilon_end + (self.epsilon - self.epsilon_end) * \
            np.exp(-1.0 * self.steps / self.epsilon_decay)

        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_t)
            return int(q_values.argmax(dim=1).item())

    def greedy_action(self, state: np.ndarray) -> int:
        """Pure greedy action (no exploration) for inference."""
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
            return int(self.policy_net(state_t).argmax(dim=1).item())

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------
    def push(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)
        self.steps += 1

    def update(self) -> Optional[float]:
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states_t     = torch.tensor(states).to(self.device)
        actions_t    = torch.tensor(actions).to(self.device)
        rewards_t    = torch.tensor(rewards).to(self.device)
        next_states_t = torch.tensor(next_states).to(self.device)
        dones_t      = torch.tensor(dones).to(self.device)

        current_q = self.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_states_t).max(1)[0]
            target_q = rewards_t + self.gamma * next_q * (1 - dones_t)

        loss = F.smooth_l1_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        if self.steps % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    # ------------------------------------------------------------------
    # Model I/O
    # ------------------------------------------------------------------
    def save(self, path: str = POLICY_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path: str = POLICY_PATH):
        state_dict = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)
        self.policy_net.eval()


def train_dqn(env, agent: DQNAgent, n_episodes: int = 500) -> List[float]:
    """
    Train the DQN agent in the given Gymnasium environment.
    Returns per-episode total reward list.
    """
    episode_rewards = []
    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset()
        total_reward = 0.0
        done = False
        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.push(obs, action, float(reward), next_obs, float(done))
            agent.update()
            obs = next_obs
            total_reward += reward
        episode_rewards.append(total_reward)
        if ep % 50 == 0:
            avg = np.mean(episode_rewards[-50:])
            print(f"  Episode {ep:4d}/{n_episodes}  avg_reward={avg:+.3f}  eps={agent.epsilon:.3f}")

    return episode_rewards
