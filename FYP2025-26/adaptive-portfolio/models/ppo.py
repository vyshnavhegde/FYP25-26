"""
Proximal Policy Optimization (PPO) agent.

PPO Overview
------------
PPO is an on-policy actor-critic algorithm that constrains policy updates
using a clipped surrogate objective, preventing destructively large steps:

  L_CLIP = E[ min(r_t * A_t,  clip(r_t, 1-ε, 1+ε) * A_t) ]

where r_t = π_new(a|s) / π_old(a|s) is the probability ratio and A_t is
the Generalised Advantage Estimate (GAE).

The full loss is:
  L = -L_CLIP + c1 * L_VF - c2 * H

  L_VF = MSE(V(s), returns)
  H    = entropy bonus (encourages exploration)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    PPO_LR, PPO_GAMMA, PPO_CLIP, PPO_EPOCHS, PPO_BATCH_SIZE,
    PPO_ENTROPY_COEF, PPO_VALUE_COEF, PPO_MAX_GRAD_NORM, SEED,
)
from models.policy_network import ActorCritic


class RolloutBuffer:
    """Stores one rollout of (obs, action, log_prob, reward, done, value)."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.obs, self.actions, self.log_probs = [], [], []
        self.rewards, self.dones, self.values  = [], [], []

    def add(self, obs, action, log_prob, reward, done, value):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)

    def compute_returns_and_advantages(
        self, last_value: float, gamma: float = PPO_GAMMA, lam: float = 0.95
    ):
        """GAE-λ advantage estimation."""
        rewards  = np.array(self.rewards, dtype=np.float32)
        dones    = np.array(self.dones,   dtype=np.float32)
        values   = np.array(self.values,  dtype=np.float32)

        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            next_val = last_value if t == T - 1 else values[t + 1]
            delta    = rewards[t] + gamma * next_val * (1 - dones[t]) - values[t]
            gae      = delta + gamma * lam * (1 - dones[t]) * gae
            advantages[t] = gae

        returns = advantages + values
        return returns, advantages

    def to_tensors(self, device):
        obs      = torch.FloatTensor(np.array(self.obs)).to(device)
        actions  = torch.FloatTensor(np.array(self.actions)).to(device)
        log_probs= torch.FloatTensor(np.array(self.log_probs)).to(device)
        return obs, actions, log_probs


class PPOAgent:
    """
    PPO agent wrapping ActorCritic.

    Parameters
    ----------
    n_features : int  – features per timestep
    lookback   : int  – sequence length
    n_assets   : int  – number of assets
    device     : str  – 'cpu' or 'cuda'
    """

    def __init__(self, n_features: int, lookback: int, n_assets: int, device: str = "cpu"):
        torch.manual_seed(SEED)
        self.device  = torch.device(device)
        self.network = ActorCritic(n_features, lookback, n_assets).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=PPO_LR, eps=1e-5)
        self.buffer  = RolloutBuffer()

    # ── interaction ───────────────────────────────────────────────────────────

    @torch.no_grad()
    def select_action(self, obs: np.ndarray):
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        action, log_prob, _, value = self.network.get_action_and_value(obs_t)
        return (
            action.squeeze(0).cpu().numpy(),
            log_prob.item(),
            value.item(),
        )

    # ── learning ──────────────────────────────────────────────────────────────

    def update(self, last_value: float) -> dict:
        returns, advantages = self.buffer.compute_returns_and_advantages(last_value)
        returns     = torch.FloatTensor(returns).to(self.device)
        advantages  = torch.FloatTensor(advantages).to(self.device)
        advantages  = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs, actions, old_log_probs = self.buffer.to_tensors(self.device)

        dataset = TensorDataset(obs, actions, old_log_probs, returns, advantages)
        loader  = DataLoader(dataset, batch_size=PPO_BATCH_SIZE, shuffle=True)

        stats = {"policy_loss": 0, "value_loss": 0, "entropy": 0}

        for _ in range(PPO_EPOCHS):
            for batch in loader:
                b_obs, b_act, b_old_lp, b_ret, b_adv = batch

                _, new_lp, entropy, new_val = self.network.get_action_and_value(b_obs, b_act)

                ratio = (new_lp - b_old_lp).exp()
                surr1 = ratio * b_adv
                surr2 = ratio.clamp(1 - PPO_CLIP, 1 + PPO_CLIP) * b_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss  = nn.functional.mse_loss(new_val, b_ret)
                entropy_loss= -entropy.mean()

                loss = (
                    policy_loss
                    + PPO_VALUE_COEF  * value_loss
                    + PPO_ENTROPY_COEF * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), PPO_MAX_GRAD_NORM)
                self.optimizer.step()

                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"]  += value_loss.item()
                stats["entropy"]     += (-entropy_loss).item()

        self.buffer.clear()
        n = PPO_EPOCHS * len(loader)
        return {k: v / n for k, v in stats.items()}

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.network.state_dict(), path)
        print(f"Model saved -> {path}")

    def load(self, path: str):
        self.network.load_state_dict(torch.load(path, map_location=self.device))
        self.network.eval()
        print(f"Model loaded <- {path}")
