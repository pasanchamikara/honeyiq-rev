"""Tests for the HoneypotEnv Gymnasium environment and DQN agent."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pytest

from app.features import NUM_FEATURES, NUM_ACTIONS, ACTIONS, THREAT_LEVEL
from app.rl_env import HoneypotEnv, _REWARD_TABLE
from app.rl_agent import DQNAgent, QNetwork, ReplayBuffer


class TestHoneypotEnv:
    @pytest.fixture
    def env(self):
        n = 200
        sessions = np.random.randn(n, NUM_FEATURES).astype(np.float32)
        labels = np.random.randint(0, 10, n)
        return HoneypotEnv(sessions=sessions, labels=labels)

    def test_observation_space(self, env):
        obs, _ = env.reset()
        assert obs.shape == (NUM_FEATURES,)
        assert env.observation_space.contains(obs)

    def test_action_space(self, env):
        assert env.action_space.n == NUM_ACTIONS

    def test_step_returns_correct_shapes(self, env):
        obs, _ = env.reset()
        for action in range(NUM_ACTIONS):
            env.reset()
            next_obs, reward, terminated, truncated, info = env.step(action)
            assert next_obs.shape == (NUM_FEATURES,)
            assert isinstance(reward, float)
            assert terminated is True  # single-step episodes

    def test_reward_table_coverage(self):
        for threat_level in range(5):
            for action_name in ACTIONS.values():
                assert action_name in _REWARD_TABLE[threat_level]

    def test_optimal_action(self, env):
        obs, info = env.reset()
        threat = info["threat_level"]
        opt = env.optimal_action()
        rewards = _REWARD_TABLE[threat]
        best_reward = max(rewards[ACTIONS[a]] for a in range(NUM_ACTIONS))
        assert rewards[ACTIONS[opt]] == best_reward

    def test_no_data_env(self):
        env = HoneypotEnv()
        obs, _ = env.reset()
        assert obs.shape == (NUM_FEATURES,)

    def test_seed_reproducibility(self):
        sessions = np.random.randn(50, NUM_FEATURES).astype(np.float32)
        labels = np.random.randint(0, 10, 50)
        env1 = HoneypotEnv(sessions=sessions, labels=labels)
        env2 = HoneypotEnv(sessions=sessions, labels=labels)
        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=42)
        np.testing.assert_array_equal(obs1, obs2)


class TestDQNAgent:
    @pytest.fixture
    def agent(self):
        return DQNAgent(epsilon_start=0.0)  # greedy for tests

    def test_select_action_valid(self, agent):
        state = np.random.randn(NUM_FEATURES).astype(np.float32)
        action = agent.select_action(state)
        assert 0 <= action < NUM_ACTIONS

    def test_greedy_action_deterministic(self, agent):
        state = np.random.randn(NUM_FEATURES).astype(np.float32)
        a1 = agent.greedy_action(state)
        a2 = agent.greedy_action(state)
        assert a1 == a2

    def test_update_returns_none_when_buffer_empty(self, agent):
        result = agent.update()
        assert result is None

    def test_update_returns_loss_when_enough_samples(self, agent):
        for _ in range(agent.batch_size + 10):
            s = np.random.randn(NUM_FEATURES).astype(np.float32)
            a = np.random.randint(NUM_ACTIONS)
            r = float(np.random.randn())
            s2 = np.random.randn(NUM_FEATURES).astype(np.float32)
            agent.push(s, a, r, s2, False)
        loss = agent.update()
        assert loss is not None
        assert loss >= 0.0

    def test_save_load(self, agent, tmp_path):
        path = str(tmp_path / "policy.pt")
        state = np.random.randn(NUM_FEATURES).astype(np.float32)
        a1 = agent.greedy_action(state)
        agent.save(path)

        agent2 = DQNAgent()
        agent2.load(path)
        a2 = agent2.greedy_action(state)
        assert a1 == a2


class TestReplayBuffer:
    def test_push_and_sample(self):
        buf = ReplayBuffer(capacity=100)
        for i in range(50):
            s = np.zeros(NUM_FEATURES)
            buf.push(s, 0, 1.0, s, False)
        states, actions, rewards, next_states, dones = buf.sample(10)
        assert states.shape == (10, NUM_FEATURES)
        assert len(actions) == 10
