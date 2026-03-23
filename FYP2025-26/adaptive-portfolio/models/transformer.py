"""
Transformer Encoder for temporal financial feature extraction.

Role in the system
------------------
The Transformer replaces a simple MLP as the feature extractor in the PPO
policy/value networks.  It processes a (lookback, n_features) sequence and
outputs a fixed-size embedding that captures cross-asset temporal patterns.

Architecture
------------
  Input  : (batch, lookback, n_features)
  Linear projection → d_model
  Positional encoding (sinusoidal)
  N × TransformerEncoderLayer (multi-head self-attention + FFN)
  Mean-pool over time → (batch, d_model)
"""

import math
import torch
import torch.nn as nn
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    TRANSFORMER_D_MODEL, TRANSFORMER_NHEAD,
    TRANSFORMER_LAYERS, TRANSFORMER_DIM_FF, TRANSFORMER_DROPOUT,
)


class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, d_model)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class FinancialTransformerEncoder(nn.Module):
    """
    Transformer encoder that converts a multi-asset time-series window
    into a compact embedding vector.

    Parameters
    ----------
    n_features : int   – number of input features per timestep
    d_model    : int   – internal model dimension
    nhead      : int   – number of attention heads
    num_layers : int   – number of encoder layers
    dim_ff     : int   – feedforward hidden size
    dropout    : float – dropout probability
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = TRANSFORMER_D_MODEL,
        nhead: int = TRANSFORMER_NHEAD,
        num_layers: int = TRANSFORMER_LAYERS,
        dim_ff: int = TRANSFORMER_DIM_FF,
        dropout: float = TRANSFORMER_DROPOUT,
    ):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc    = SinusoidalPositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,   # (batch, seq, d_model)
            norm_first=True,    # Pre-LN for training stability
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm    = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, lookback, n_features)
        returns : (batch, d_model)
        """
        x = self.input_proj(x)          # (B, L, d_model)
        x = self.pos_enc(x)
        x = self.encoder(x)             # (B, L, d_model)
        x = self.norm(x)
        return x.mean(dim=1)            # mean-pool → (B, d_model)
