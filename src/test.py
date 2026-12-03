"""Evaluate a trained DQN on CartPole-v1 with the greedy policy.

Usage (from the repo root):
    python src/test.py                 # 100 evaluation episodes, prints stats
    python src/test.py --video         # also records one episode to results/videos/
"""

import argparse
from pathlib import Path

import gymnasium as gym
import imageio
import numpy as np
import torch

from dqn import DQN

ROOT = Path(__file__).resolve().parent.parent


def evaluate(model_path=ROOT / "results/models/dqn_cartpole.pth", episodes=100, seed=10_000, video=False):
    env = gym.make("CartPole-v1", render_mode="rgb_array" if video else None)
    q_net = DQN(env.observation_space.shape[0], env.action_space.n)
    q_net.load_state_dict(torch.load(model_path, weights_only=True))
    q_net.eval()

    returns = []
    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        total, frames, done = 0.0, [], False
        while not done:
            with torch.no_grad():
                action = q_net(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)).argmax(-1).item()
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
            if video and ep == 0:
                frames.append(env.render())
        returns.append(total)
        if video and ep == 0:
            out = ROOT / "results/videos/cartpole_dqn.mp4"
            imageio.mimsave(out, frames, fps=30)
            print(f"Saved video: {out}")

    returns = np.array(returns)
    print(f"{episodes} greedy episodes on unseen seeds: mean {returns.mean():.1f} ± {returns.std():.1f}, "
          f"min {returns.min():.0f}, max {returns.max():.0f}, "
          f"{(returns >= 500).mean():.0%} reached the 500-step limit")
    return returns


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    evaluate(episodes=args.episodes, video=args.video)
