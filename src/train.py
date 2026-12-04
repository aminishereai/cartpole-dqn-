"""Train a DQN agent on CartPole-v1.

Usage (from the repo root):
    python src/train.py
"""

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from dqn import DQN
from replay_buffer import ReplayBuffer
from utils import plot_rewards

ROOT = Path(__file__).resolve().parent.parent

# Hyperparameters
capacity = 10000
lr = 1e-3
episodes = 500
max_episode_len = 500      # CartPole-v1's own time limit
min_threshold = 1000       # transitions collected before learning starts
gamma = 0.99
batch_size = 64
epsilon_decay = 0.99       # per episode
epsilon_min = 0.05
tau = 0.005                # soft target-network update rate (per learning step)
seed = 0


def soft_update(target_net, q_net, tau):
    """Polyak averaging: target <- tau * online + (1 - tau) * target."""
    with torch.no_grad():
        for target_param, param in zip(target_net.parameters(), q_net.parameters()):
            target_param.mul_(1 - tau).add_(tau * param)


def train():
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    env.action_space.seed(seed)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    q_net = DQN(state_dim, action_dim)
    target_net = DQN(state_dim, action_dim)
    target_net.load_state_dict(q_net.state_dict())

    buffer = ReplayBuffer(max_size=capacity)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)

    epsilon = 1.0
    rewards_per_episode = []
    best_avg = -np.inf

    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        state = torch.as_tensor(state, dtype=torch.float32)
        total_reward = 0

        for _ in range(max_episode_len):
            # epsilon-greedy
            if torch.rand(1).item() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = q_net(state.unsqueeze(0)).argmax(-1).item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state = torch.as_tensor(next_state, dtype=torch.float32)

            # only true termination ends the return; a time-limit cut still bootstraps
            buffer.add(state, action, reward, next_state, terminated)
            total_reward += reward

            if len(buffer) >= min_threshold:
                s_b, a_b, r_b, n_s_b, d_b = buffer.sample(batch_size)
                preds = q_net(s_b)[torch.arange(s_b.shape[0]), a_b]
                with torch.no_grad():
                    y = r_b + gamma * target_net(n_s_b).max(-1)[0] * (1 - d_b)
                loss = F.mse_loss(preds, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                soft_update(target_net, q_net, tau)

            state = next_state
            if terminated or truncated:
                break

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_per_episode.append(total_reward)

        avg = np.mean(rewards_per_episode[-20:])
        if len(rewards_per_episode) >= 20 and avg >= best_avg:
            best_avg = avg
            torch.save(q_net.state_dict(), ROOT / "results/models/dqn_cartpole.pth")
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1} | epsilon {epsilon:.3f} | reward {total_reward:.0f} | avg(20) {avg:.1f}")

    plot_rewards(rewards_per_episode, window=20, save_path=ROOT / "results/plots/Reward_curve_cartpole.png")
    print(f"Best 20-episode average: {best_avg:.1f}; checkpoint saved to results/models/dqn_cartpole.pth")


if __name__ == "__main__":
    train()
