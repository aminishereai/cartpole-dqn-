# Deep Q-Network on CartPole

A Deep Q-Network (DQN) in PyTorch that learns to balance the pole in Gymnasium's **CartPole-v1**, built from the core pieces of the original DQN paper: experience replay, a target network, and ε-greedy exploration.

![Python](https://img.shields.io/badge/python-3.10+-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-DQN-EE4C2C) ![Gymnasium](https://img.shields.io/badge/Gymnasium-CartPole--v1-green)

![Trained agent](results/videos/cartpole_dqn.gif)

## Results

The included checkpoint (`results/models/dqn_cartpole.pth`) was evaluated with the greedy policy on 100 episodes with seeds never used in training:

| Metric | Value |
|---|---|
| Mean return | **500.0 ± 0.0** |
| Episodes reaching the 500-step limit | **100 / 100** |

500 is the maximum possible return in CartPole-v1, so the agent balances the pole for the full episode every time.

![Training curve](results/plots/Reward_curve_cartpole.png)

## How it works

- **Q-network** (`src/dqn.py`): MLP, 4 → 100 → 100 → 2 with ReLU, mapping the cart/pole state to a Q-value per action.
- **Replay buffer** (`src/replay_buffer.py`): circular buffer of 10,000 transitions; learning starts after 1,000 and samples random minibatches of 64, which breaks the correlation between consecutive steps.
- **Bellman target**: `y = r + γ · maxₐ′ Q_target(s′, a′) · (1 − terminated)`. Time-limit truncation still bootstraps, because the pole hadn't fallen.
- **Target network**: a copy of the Q-network updated by Polyak averaging (`τ = 0.005`) after every learning step, which keeps the targets from chasing themselves.
- **Exploration**: ε-greedy, decayed per episode from 1.0 to 0.05.

| Hyperparameter | Value |
|---|---|
| Episodes | 500 |
| Optimiser | Adam, lr 1e-3 |
| Discount γ | 0.99 |
| Batch size | 64 |
| Replay capacity / warm-up | 10,000 / 1,000 |
| Target update τ | 0.005 per step |

## Run it

```bash
git clone https://github.com/aminishereai/cartpole-dqn-.git
cd cartpole-dqn-
pip install -r requirements.txt

python src/test.py            # evaluate the included checkpoint (100 episodes)
python src/test.py --video    # also record results/videos/cartpole_dqn.mp4
python src/train.py           # train from scratch, keeps the best checkpoint
```

Training on a laptop CPU takes about 10 minutes. A fresh run of the current script reached a best 20-episode training average of 484.8; DQN on CartPole is sensitive to the seed, so individual runs vary. The notebook in `notebooks/DQN_CartPole.ipynb` walks through the same agent step by step.

## Project structure

```
├── src/
│   ├── dqn.py             # Q-network
│   ├── replay_buffer.py   # experience replay
│   ├── train.py           # training loop, soft target updates, checkpointing
│   ├── test.py            # greedy evaluation + video recording
│   └── utils.py           # reward-curve plotting
├── notebooks/DQN_CartPole.ipynb
└── results/               # checkpoint, training curve, demo video
```

## What I learned

- Why a replay buffer and a target network are both needed to keep Q-learning with a neural network from diverging.
- The difference between termination and truncation, and why it matters for the Bellman target.
- How the Bellman equation turns into a regression loss in PyTorch.

## Next steps

- Double DQN to reduce overestimation bias
- Prioritised experience replay
- LunarLander for a harder control task

## Author

Built by [Amin Giri](https://github.com/aminishereai). See also my tabular [Q-Learning Taxi agent](https://github.com/aminishereai/Q-Learning-Taxi-Agent-).
