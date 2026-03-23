"""
Actor-Critic policy network backed by the Transformer encoder.

Architecture
------------
  Observation → split into [sequence_part | weights_part]
  sequence_part → FinancialTransformerEncoder → embedding
  concat(embedding, weights_part) → shared MLP trunk
  trunk → Actor head  (mean + log_std for continuous actions)
       → Critic head (scalar value)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import TRANSFORMER_D_MODEL, N_ASSETS, LOOKBACK
from models.transformer import FinancialTransformerEncoder


class ActorCritic(nn.Module):
    """
    Combined Actor-Critic network for PPO.

    Parameters
    ----------
    n_features  : features per timestep (lookback dimension)
    lookback    : sequence length
    n_assets    : number of tradeable assets
    d_model     : Transformer embedding size
    hidden_size : MLP trunk hidden size
    """

    def __init__(
        self,
        n_features: int,
        lookback: int = LOOKBACK,
        n_assets: int = N_ASSETS,
        d_model: int = TRANSFORMER_D_MODEL,
        hidden_size: int = 256,
    ):
        super().__init__()
        self.lookback   = lookback
        self.n_features = n_features
        self.n_assets   = n_assets

        # Transformer backbone
        self.transformer = FinancialTransformerEncoder(n_features, d_model=d_model)

        # Shared trunk: transformer embedding + current weights + cash
        trunk_in = d_model + n_assets + 1
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
        )

        # Actor: outputs mean of Gaussian policy
        self.actor_mean    = nn.Linear(hidden_size, n_assets)
        self.actor_log_std = nn.Parameter(torch.zeros(n_assets))

        # Critic: scalar value estimate
        self.critic = nn.Linear(hidden_size, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.zeros_(m.bias)

    def _split_obs(self, obs: torch.Tensor):
        """Split flat observation into sequence tensor and weight vector."""
        seq_len = self.lookback * self.n_features
        seq_flat = obs[:, :seq_len]
        weights  = obs[:, seq_len:]                          # (B, n_assets+1)
        seq = seq_flat.view(-1, self.lookback, self.n_features)
        return seq, weights

    def forward(self, obs: torch.Tensor):
        seq, weights = self._split_obs(obs)
        emb   = self.transformer(seq)                        # (B, d_model)
        trunk = self.trunk(torch.cat([emb, weights], dim=1)) # (B, hidden)
        mean  = self.actor_mean(trunk)
        value = self.critic(trunk).squeeze(-1)
        return mean, self.actor_log_std.expand_as(mean), value

    def get_action_and_value(self, obs: torch.Tensor, action=None):
        mean, log_std, value = self.forward(obs)
        std  = log_std.exp()
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy  = dist.entropy().sum(-1)
        return action, log_prob, entropy, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        _, _, value = self.forward(obs)
        return value
