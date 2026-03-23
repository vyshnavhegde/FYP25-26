"""
Custom Portfolio Environment (Gymnasium-compatible).

State  : [market_features (lookback × n_features), current_weights (n_assets+1)]
Action : continuous allocation weights for each asset (softmax-normalised)
Reward : Sortino ratio increment, penalised for drawdown and turnover
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    N_ASSETS, LOOKBACK, INITIAL_CASH, TRANSACTION_COST, REWARD_SCALING
)


class PortfolioEnv(gym.Env):
    """
    Multi-asset portfolio environment.

    Parameters
    ----------
    sequences   : (T, lookback, n_features) normalised feature sequences
    returns     : (T, n_assets) raw daily returns aligned to sequences
    initial_cash: starting portfolio value
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        sequences: np.ndarray,
        returns: np.ndarray,
        initial_cash: float = INITIAL_CASH,
        transaction_cost: float = TRANSACTION_COST,
        reward_scaling: float = REWARD_SCALING,
    ):
        super().__init__()
        assert len(sequences) == len(returns), "sequences and returns must align"

        self.sequences        = sequences          # (T, L, F)
        self.returns          = returns            # (T, N)
        self.initial_cash     = initial_cash
        self.transaction_cost = transaction_cost
        self.reward_scaling   = reward_scaling

        T, L, F = sequences.shape
        self.n_steps  = T
        self.lookback = L
        self.n_feat   = F
        self.n_assets = returns.shape[1]

        # Observation: flattened sequence + current weights (assets + cash)
        obs_dim = L * F + self.n_assets + 1
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Action: raw logits → softmax → weights (assets + cash slot)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_assets,), dtype=np.float32
        )

        self.reset()

    # ── helpers ───────────────────────────────────────────────────────────────

    def _weights_from_action(self, action: np.ndarray) -> np.ndarray:
        """Softmax over action → asset weights; remainder goes to cash."""
        exp = np.exp(action - action.max())
        w = exp / exp.sum()
        return w  # sums to 1, all in assets (cash = 0 for simplicity)

    def _get_obs(self) -> np.ndarray:
        seq_flat = self.sequences[self.t].flatten()
        return np.concatenate([seq_flat, self.weights, [self.cash_frac]]).astype(np.float32)

    def _portfolio_return(self, weights: np.ndarray, asset_returns: np.ndarray) -> float:
        return float(np.dot(weights, asset_returns))

    def _turnover_cost(self, old_w: np.ndarray, new_w: np.ndarray) -> float:
        return self.transaction_cost * np.sum(np.abs(new_w - old_w))

    # ── gym interface ─────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t          = 0
        self.portfolio_value = self.initial_cash
        self.weights    = np.ones(self.n_assets, dtype=np.float32) / self.n_assets
        self.cash_frac  = 0.0
        self.peak_value = self.initial_cash
        self.daily_returns_history = []
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        new_weights = self._weights_from_action(action)
        asset_ret   = self.returns[self.t]          # (n_assets,)

        # Transaction cost
        cost = self._turnover_cost(self.weights, new_weights)

        # Portfolio return
        port_ret = self._portfolio_return(new_weights, asset_ret) - cost

        # Update portfolio value
        self.portfolio_value *= (1.0 + port_ret)
        self.weights = new_weights
        self.daily_returns_history.append(port_ret)

        # Drawdown penalty
        self.peak_value = max(self.peak_value, self.portfolio_value)
        drawdown = (self.peak_value - self.portfolio_value) / self.peak_value

        # Reward: Sortino-like (penalise downside only)
        reward = self._compute_reward(port_ret, drawdown)

        self.t += 1
        terminated = self.t >= self.n_steps
        obs = self._get_obs() if not terminated else np.zeros(self.observation_space.shape, dtype=np.float32)

        info = {
            "portfolio_value": self.portfolio_value,
            "weights": self.weights.copy(),
            "port_return": port_ret,
            "drawdown": drawdown,
        }
        return obs, reward, terminated, False, info

    def _compute_reward(self, port_ret: float, drawdown: float) -> float:
        """
        Incremental Sortino-style reward.
        Uses rolling window of recent returns to estimate downside deviation.
        """
        hist = self.daily_returns_history
        if len(hist) < 5:
            sortino = port_ret
        else:
            recent = np.array(hist[-60:])
            mean_r = recent.mean()
            downside = recent[recent < 0]
            downside_std = downside.std() if len(downside) > 1 else 1e-6
            sortino = mean_r / (downside_std + 1e-8)

        reward = sortino - 2.0 * drawdown
        return float(reward * self.reward_scaling)
