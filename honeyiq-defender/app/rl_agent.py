"""
D3QN: Double Dueling DQN with Prioritized Experience Replay.

Improvements over the original vanilla DQN:
  - Dueling architecture: V(s) + [A(s,a) - mean A] avoids conflating state
    value with action advantage, improving stability on low-information states.
  - Double DQN: the policy net selects the next action; the target net
    evaluates it. This decouples selection from evaluation and removes the
    systematic Q-value overestimation present in vanilla DQN.
  - Prioritized Experience Replay: a SumTree samples transitions proportional
    to their TD error, so rare or hard transitions are replayed more. IS weights
    correct for the sampling bias.
  - Fixed linear epsilon schedule driven by a step counter, not the
    self-referential exponential formula in the original code.
  - Checkpoints include loss / Q-value history for post-training analysis.

Backwards compatibility
  - DQNAgent is an alias for DDQNAgent.
  - QNetwork and ReplayBuffer are kept verbatim for test compatibility.
  - train_dqn(env, agent, n_episodes) signature is unchanged.
"""
import os
import random
from collections import deque
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import NUM_FEATURES, NUM_ACTIONS, ACTIONS

POLICY_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "rl_policy.pt")


# ---------------------------------------------------------------------------
# Legacy classes — kept for test backward compatibility
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """Original Q-value network (kept for test compatibility)."""

    def __init__(self, state_dim: int = NUM_FEATURES, action_dim: int = NUM_ACTIONS,
                 hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Uniform experience replay (kept for test compatibility)."""

    def __init__(self, capacity: int = 10000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states,      dtype=np.float32),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones,       dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# ---------------------------------------------------------------------------
# SumTree for O(log n) priority sampling
# ---------------------------------------------------------------------------

class SumTree:
    """
    Fixed-capacity binary sum-tree.
    Leaf nodes store individual priorities; internal nodes store sums.
    Supports O(log n) add, update, and stratified sampling.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data: list = [None] * capacity
        self._write = 0
        self.n_entries = 0

    @property
    def total(self) -> float:
        return float(self.tree[0])

    def _propagate(self, idx: int, delta: float) -> None:
        parent = (idx - 1) // 2
        self.tree[parent] += delta
        if parent != 0:
            self._propagate(parent, delta)

    def add(self, priority: float, data) -> None:
        leaf = self._write + self.capacity - 1
        self.data[self._write] = data
        self.update(leaf, priority)
        self._write = (self._write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, leaf_idx: int, priority: float) -> None:
        delta = priority - self.tree[leaf_idx]
        self.tree[leaf_idx] = priority
        self._propagate(leaf_idx, delta)

    def get(self, s: float) -> Tuple[int, float, object]:
        """Walk the tree for cumulative value s; return (leaf_idx, priority, data)."""
        idx = 0
        while True:
            left = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                break
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = right
        data_idx = idx - self.capacity + 1
        return idx, float(self.tree[idx]), self.data[data_idx]

    def __len__(self) -> int:
        return self.n_entries


# ---------------------------------------------------------------------------
# Prioritized Experience Replay buffer
# ---------------------------------------------------------------------------

class PrioritizedReplayBuffer:
    """
    Experience replay with TD-error based sampling.

    Transitions are assigned priority p = (|δ| + ε) ^ alpha.
    Sampling probability P(i) = p_i / Σ p.
    Importance-sampling weights w_i = (N · P(i)) ^ (−β), normalised by max w.
    β is annealed from beta_start to 1.0 over beta_frames steps.
    """

    def __init__(
        self,
        capacity: int = 20000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 50000,
        epsilon: float = 1e-6,
    ) -> None:
        self._tree = SumTree(capacity)
        self.alpha = alpha
        self.beta = beta_start
        self._beta_start = beta_start
        self._beta_frames = beta_frames
        self._beta_frame = 0
        self._max_priority = 1.0
        self._epsilon = epsilon

    def push(self, state, action, reward, next_state, done) -> None:
        self._tree.add(
            self._max_priority ** self.alpha,
            (state, action, reward, next_state, done),
        )

    def sample(self, batch_size: int):
        """
        Returns (states, actions, rewards, next_states, dones, weights, tree_indices).
        weights are float32 IS correction factors.
        """
        self._beta_frame += 1
        self.beta = min(
            1.0,
            self._beta_start
            + self._beta_frame * (1.0 - self._beta_start) / self._beta_frames,
        )

        total = self._tree.total
        segment = total / batch_size

        indices, priorities, transitions = [], [], []
        for i in range(batch_size):
            s = random.uniform(segment * i, segment * (i + 1))
            s = min(s, total - 1e-9)
            idx, priority, data = self._tree.get(s)
            if data is None:
                idx, priority, data = self._tree.get(random.uniform(0, total))
            indices.append(idx)
            priorities.append(max(float(priority), self._epsilon))
            transitions.append(data)

        n = self._tree.n_entries
        probs = np.array(priorities, dtype=np.float64) / total
        weights = (n * probs) ** (-self.beta)
        weights = (weights / weights.max()).astype(np.float32)

        states, actions, rewards, next_states, dones = zip(*transitions)
        return (
            np.array(states,      dtype=np.float32),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones,       dtype=np.float32),
            weights,
            indices,
        )

    def update_priorities(self, indices, td_errors) -> None:
        for idx, err in zip(indices, td_errors):
            priority = (float(abs(err)) + self._epsilon) ** self.alpha
            self._tree.update(int(idx), priority)
            self._max_priority = max(self._max_priority, priority)

    def __len__(self) -> int:
        return self._tree.n_entries


# ---------------------------------------------------------------------------
# Dueling Q-network
# ---------------------------------------------------------------------------

class DuelingQNetwork(nn.Module):
    """
    Dueling DQN architecture.

    Shared trunk → two heads:
      value_head:     V(s)         scalar
      advantage_head: A(s, a)      vector over actions

    Q(s, a) = V(s) + [A(s, a) − mean_a A(s, a)]

    The mean-subtraction ensures identifiability and prevents the value
    stream from absorbing all of the advantage signal.
    """

    def __init__(
        self,
        state_dim: int = NUM_FEATURES,
        action_dim: int = NUM_ACTIONS,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        v = self.value_head(h)                           # (B, 1)
        a = self.advantage_head(h)                       # (B, action_dim)
        return v + (a - a.mean(dim=-1, keepdim=True))    # (B, action_dim)


# ---------------------------------------------------------------------------
# D3QN Agent
# ---------------------------------------------------------------------------

class DDQNAgent:
    """
    Double Dueling DQN with Prioritized Experience Replay (D3QN).

    Epsilon schedule: linear from epsilon_start to epsilon_end over
    epsilon_decay environment steps — driven by a fixed step counter,
    not a self-referential formula.

    Checkpoint format (dict keys):
      policy_net, target_net, env_steps, train_steps,
      loss_history, q_mean_history
    Legacy flat state-dicts from the original vanilla DQNAgent are detected
    in load() and a warning is printed (weights are not transferred since the
    architecture changed from QNetwork to DuelingQNetwork).
    """

    def __init__(
        self,
        state_dim: int = NUM_FEATURES,
        action_dim: int = NUM_ACTIONS,
        hidden_dim: int = 256,
        lr: float = 5e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: int = 10000,
        buffer_size: int = 20000,
        batch_size: int = 128,
        target_update: int = 300,
        per_alpha: float = 0.6,
        per_beta_start: float = 0.4,
        # absorb any extra kwargs from old call sites
        **_kwargs,
    ) -> None:
        self.action_dim = action_dim
        self.gamma = gamma
        self._eps_start = epsilon_start
        self._eps_end = epsilon_end
        self._eps_decay = max(epsilon_decay, 1)
        self.batch_size = batch_size
        self.target_update = target_update

        self._env_steps = 0
        self._train_steps = 0

        self.loss_history:    List[float] = []
        self.q_mean_history:  List[float] = []

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = DuelingQNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net = DuelingQNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer = PrioritizedReplayBuffer(
            capacity=buffer_size,
            alpha=per_alpha,
            beta_start=per_beta_start,
            beta_frames=self._eps_decay,
        )

    # ------------------------------------------------------------------
    # Epsilon (property so reading agent.epsilon always gives current value)
    # ------------------------------------------------------------------

    @property
    def epsilon(self) -> float:
        """Linear decay from _eps_start to _eps_end over _eps_decay env steps."""
        frac = min(1.0, self._env_steps / self._eps_decay)
        return self._eps_start + frac * (self._eps_end - self._eps_start)

    @epsilon.setter
    def epsilon(self, _value) -> None:
        # Absorb external writes silently (train_dqn never writes it,
        # but guard against unexpected call sites).
        pass

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-greedy action for training."""
        self._env_steps += 1
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        return self.greedy_action(state)

    def greedy_action(self, state: np.ndarray) -> int:
        """Deterministic greedy action for inference (no exploration)."""
        with torch.no_grad():
            t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
            return int(self.policy_net(t).argmax(dim=1).item())

    # ------------------------------------------------------------------
    # Experience storage
    # ------------------------------------------------------------------

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.push(state, action, reward, next_state, done)

    # ------------------------------------------------------------------
    # Learning step
    # ------------------------------------------------------------------

    def update(self) -> Optional[float]:
        """One gradient step with Double DQN target + IS-weighted Huber loss."""
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, weights, tree_idxs = \
            self.buffer.sample(self.batch_size)

        states_t      = torch.tensor(states).to(self.device)
        actions_t     = torch.tensor(actions).to(self.device)
        rewards_t     = torch.tensor(rewards).to(self.device)
        next_states_t = torch.tensor(next_states).to(self.device)
        dones_t       = torch.tensor(dones).to(self.device)
        weights_t     = torch.tensor(weights).to(self.device)

        # Double DQN: policy net selects, target net evaluates
        with torch.no_grad():
            next_actions = self.policy_net(next_states_t).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states_t).gather(1, next_actions).squeeze(1)
            target_q = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        current_q = self.policy_net(states_t).gather(
            1, actions_t.unsqueeze(1)
        ).squeeze(1)

        td_errors = (target_q - current_q).detach().abs().cpu().numpy()
        self.buffer.update_priorities(tree_idxs, td_errors)

        element_loss = F.smooth_l1_loss(current_q, target_q, reduction="none")
        loss = (weights_t * element_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        self._train_steps += 1
        if self._train_steps % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        loss_val = float(loss.item())
        self.loss_history.append(loss_val)
        self.q_mean_history.append(float(current_q.mean().item()))
        return loss_val

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = POLICY_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "policy_net":     self.policy_net.state_dict(),
                "target_net":     self.target_net.state_dict(),
                "env_steps":      self._env_steps,
                "train_steps":    self._train_steps,
                "loss_history":   self.loss_history[-2000:],
                "q_mean_history": self.q_mean_history[-2000:],
            },
            path,
        )

    def load(self, path: str = POLICY_PATH) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and "policy_net" in ckpt:
            self.policy_net.load_state_dict(ckpt["policy_net"])
            self.target_net.load_state_dict(
                ckpt.get("target_net", ckpt["policy_net"])
            )
            self._env_steps    = ckpt.get("env_steps", 0)
            self._train_steps  = ckpt.get("train_steps", 0)
            self.loss_history   = list(ckpt.get("loss_history", []))
            self.q_mean_history = list(ckpt.get("q_mean_history", []))
        else:
            print(
                "[rl_agent] WARNING: legacy checkpoint (vanilla DQN architecture). "
                "Weights not restored — starting with fresh D3QN weights."
            )
        self.policy_net.eval()


# ---------------------------------------------------------------------------
# Backwards-compatible alias
# ---------------------------------------------------------------------------

DQNAgent = DDQNAgent


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_dqn(env, agent: DDQNAgent, n_episodes: int = 500) -> List[float]:
    """
    Train the agent for n_episodes.
    Returns per-episode total-reward list.
    Prints a summary line every 50 episodes.
    """
    episode_rewards: List[float] = []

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

        if ep % 50 == 0 or ep == n_episodes:
            avg_r    = float(np.mean(episode_rewards[-50:]))
            avg_loss = float(np.mean(agent.loss_history[-50:])) if agent.loss_history else 0.0
            avg_q    = float(np.mean(agent.q_mean_history[-50:])) if agent.q_mean_history else 0.0
            print(
                f"  Episode {ep:4d}/{n_episodes}  "
                f"avg_r={avg_r:+.3f}  eps={agent.epsilon:.3f}  "
                f"loss={avg_loss:.4f}  avg_Q={avg_q:+.3f}"
            )

    return episode_rewards
