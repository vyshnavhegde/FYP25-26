"""
TimeGAN-inspired GAN for synthetic financial time-series generation.

GAN Contribution
----------------
Financial data is scarce for rare regimes (crashes, rallies, sideways).
The GAN learns the joint distribution of multi-asset return sequences and
generates synthetic episodes that:
  1. Augment the training dataset (more diverse trajectories)
  2. Expose the PPO agent to extreme but plausible market conditions
  3. Improve out-of-sample generalisation

Architecture
------------
Generator  : noise (z) → GRU → Linear → synthetic sequence (seq_len, n_feat)
Discriminator: real/fake sequence → GRU → Linear → scalar (real probability)

Training uses the standard minimax objective with gradient penalty (WGAN-GP)
for stable training on financial data.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    GAN_SEQ_LEN, GAN_HIDDEN, GAN_LAYERS, GAN_LR,
    GAN_EPOCHS, GAN_BATCH_SIZE, SEED,
)


# ── Generator ─────────────────────────────────────────────────────────────────

class Generator(nn.Module):
    def __init__(self, noise_dim: int, hidden: int, n_layers: int, n_features: int, seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.noise_dim = noise_dim
        self.gru = nn.GRU(noise_dim, hidden, n_layers, batch_first=True)
        self.out = nn.Sequential(
            nn.Linear(hidden, n_features),
            nn.Tanh(),   # outputs in [-1, 1], matching normalised data range
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (batch, seq_len, noise_dim)
        h, _ = self.gru(z)
        return self.out(h)   # (batch, seq_len, n_features)


# ── Discriminator ─────────────────────────────────────────────────────────────

class Discriminator(nn.Module):
    def __init__(self, n_features: int, hidden: int, n_layers: int):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, n_layers, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        h, _ = self.gru(x)
        return self.out(h[:, -1, :]).squeeze(-1)   # (batch,)


# ── Gradient Penalty (WGAN-GP) ────────────────────────────────────────────────

def gradient_penalty(disc: nn.Module, real: torch.Tensor, fake: torch.Tensor, device) -> torch.Tensor:
    B = real.size(0)
    alpha = torch.rand(B, 1, 1, device=device)
    interp = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_interp = disc(interp)
    grads = torch.autograd.grad(
        outputs=d_interp, inputs=interp,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True, retain_graph=True,
    )[0]
    gp = ((grads.norm(2, dim=(1, 2)) - 1) ** 2).mean()
    return gp


# ── TimeGAN wrapper ───────────────────────────────────────────────────────────

class TimeGAN:
    """
    Wraps Generator + Discriminator with WGAN-GP training.

    Parameters
    ----------
    n_features : int  – features per timestep
    seq_len    : int  – length of generated sequences
    noise_dim  : int  – latent noise dimension
    hidden     : int  – GRU hidden size
    n_layers   : int  – GRU layers
    device     : str
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int = GAN_SEQ_LEN,
        noise_dim: int = 32,
        hidden: int = GAN_HIDDEN,
        n_layers: int = GAN_LAYERS,
        device: str = "cpu",
    ):
        torch.manual_seed(SEED)
        self.device    = torch.device(device)
        self.seq_len   = seq_len
        self.noise_dim = noise_dim
        self.n_features= n_features

        self.G = Generator(noise_dim, hidden, n_layers, n_features, seq_len).to(self.device)
        self.D = Discriminator(n_features, hidden, n_layers).to(self.device)

        self.opt_G = optim.Adam(self.G.parameters(), lr=GAN_LR, betas=(0.5, 0.9))
        self.opt_D = optim.Adam(self.D.parameters(), lr=GAN_LR, betas=(0.5, 0.9))

    def _noise(self, batch_size: int) -> torch.Tensor:
        return torch.randn(batch_size, self.seq_len, self.noise_dim, device=self.device)

    def train(
        self,
        real_sequences: np.ndarray,
        epochs: int = GAN_EPOCHS,
        batch_size: int = GAN_BATCH_SIZE,
        n_critic: int = 5,
        lambda_gp: float = 10.0,
        verbose: bool = True,
    ):
        """
        Train GAN on real_sequences: (N, seq_len, n_features).
        Discriminator is updated n_critic times per generator step (WGAN-GP).
        """
        data   = torch.FloatTensor(real_sequences).to(self.device)
        loader = DataLoader(TensorDataset(data), batch_size=batch_size, shuffle=True, drop_last=True)

        for epoch in range(1, epochs + 1):
            d_losses, g_losses = [], []

            for (real_batch,) in loader:
                B = real_batch.size(0)

                # ── Discriminator update ──────────────────────────────────
                for _ in range(n_critic):
                    fake = self.G(self._noise(B)).detach()
                    d_real = self.D(real_batch).mean()
                    d_fake = self.D(fake).mean()
                    gp     = gradient_penalty(self.D, real_batch, fake, self.device)
                    d_loss = d_fake - d_real + lambda_gp * gp

                    self.opt_D.zero_grad()
                    d_loss.backward()
                    self.opt_D.step()
                    d_losses.append(d_loss.item())

                # ── Generator update ──────────────────────────────────────
                fake   = self.G(self._noise(B))
                g_loss = -self.D(fake).mean()

                self.opt_G.zero_grad()
                g_loss.backward()
                self.opt_G.step()
                g_losses.append(g_loss.item())

            if verbose and epoch % 50 == 0:
                print(f"  GAN epoch {epoch}/{epochs} | D: {np.mean(d_losses):.4f} | G: {np.mean(g_losses):.4f}")

    @torch.no_grad()
    def generate(self, n_samples: int) -> np.ndarray:
        """Generate n_samples synthetic sequences → (n_samples, seq_len, n_features)."""
        self.G.eval()
        z    = self._noise(n_samples)
        seqs = self.G(z).cpu().numpy()
        self.G.train()
        return seqs

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"G": self.G.state_dict(), "D": self.D.state_dict()}, path)
    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.G.load_state_dict(ckpt["G"])
        self.D.load_state_dict(ckpt["D"])
        self.G.eval()
