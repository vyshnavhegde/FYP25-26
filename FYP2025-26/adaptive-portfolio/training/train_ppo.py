"""
Train PPO agent on the portfolio environment.

Two modes
---------
  --mode real   : PPO + Transformer on real data only
  --mode gan    : PPO + Transformer + GAN (real + synthetic data augmentation)

Usage
-----
  python training/train_ppo.py --mode real
  python training/train_ppo.py --mode gan
"""

import os, sys, argparse, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import (
    TICKERS, LOOKBACK, TRAIN_SPLIT, PPO_TRAIN_STEPS,
    GAN_SEQ_LEN, GAN_SYNTHETIC_RATIO, MODEL_DIR, SEED,
)
from data.downloader import download_data, align_data
from data.preprocessor import (
    build_feature_matrix, normalize_features,
    make_sequences, train_test_split_idx,
)
from environment.portfolio_env import PortfolioEnv
from models.ppo import PPOAgent
from models.gan import TimeGAN
from utils.metrics import compute_metrics


# ── helpers ───────────────────────────────────────────────────────────────────

def extract_returns(combined, tickers, dates_index):
    """Extract aligned daily returns for each ticker."""
    import pandas as pd
    closes = {}
    for t in tickers:
        closes[t] = combined[t]["Close"].reindex(dates_index)
    df = pd.DataFrame(closes).ffill().dropna()
    return df.pct_change().fillna(0).values.astype(np.float32), df.index


def build_synthetic_sequences(gan: TimeGAN, n_real: int, ratio: float, seq_len: int):
    """Generate synthetic sequences to augment training data."""
    n_synth = int(n_real * ratio)
    return gan.generate(n_synth)   # (n_synth, seq_len, n_features)


def run_episode(env: PortfolioEnv, agent: PPOAgent, rollout_steps: int):
    """Collect one rollout of rollout_steps transitions."""
    obs, _ = env.reset()
    ep_reward = 0.0

    for _ in range(rollout_steps):
        action, log_prob, value = agent.select_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        agent.buffer.add(obs, action, log_prob, reward, done, value)
        obs = next_obs
        ep_reward += reward

        if done:
            obs, _ = env.reset()

    # Bootstrap value for last state
    with torch.no_grad():
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
        last_value = agent.network.get_value(obs_t).item()

    return last_value, ep_reward


# ── main training loop ────────────────────────────────────────────────────────

def train(mode: str = "real"):
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print(f"\n{'='*50}")
    print(f"  Training mode: {mode.upper()}")
    print(f"{'='*50}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("[1/4] Loading & preprocessing data...")
    raw      = download_data()
    combined = align_data(raw)
    X, names, dates = build_feature_matrix(combined)
    split    = train_test_split_idx(len(X))
    X_norm, scaler = normalize_features(X, split)

    returns_all, ret_dates = extract_returns(combined, TICKERS, dates)

    # Align returns to sequences (sequences start at index LOOKBACK)
    X_train  = X_norm[:split]
    ret_train= returns_all[:split]

    seqs_train = make_sequences(X_train, LOOKBACK)
    ret_seq    = ret_train[LOOKBACK:]   # align with sequences

    print(f"  Train sequences : {seqs_train.shape}")
    print(f"  Train returns   : {ret_seq.shape}")

    # ── GAN augmentation ──────────────────────────────────────────────────────
    if mode == "gan":
        print("\n[2/4] Loading / training GAN for data augmentation...")
        gan_path = os.path.join(MODEL_DIR, "timegan.pt")
        n_feat   = seqs_train.shape[2]
        device   = "cuda" if torch.cuda.is_available() else "cpu"
        gan      = TimeGAN(n_features=n_feat, seq_len=LOOKBACK, device=device)

        if os.path.exists(gan_path):
            gan.load(gan_path)
            print(f"  GAN loaded from {gan_path}")
        else:
            print("  GAN checkpoint not found — run train_gan.py first.")
            print("  Falling back to real-data-only training.")
            mode = "real"

        if mode == "gan":
            synth = build_synthetic_sequences(gan, len(seqs_train), GAN_SYNTHETIC_RATIO, LOOKBACK)
            # For synthetic sequences we reuse the last real return row (approximation)
            synth_ret = np.tile(ret_seq[-1], (len(synth), 1))
            seqs_train = np.concatenate([seqs_train, synth], axis=0)
            ret_seq    = np.concatenate([ret_seq, synth_ret], axis=0)
            # Shuffle
            idx = np.random.permutation(len(seqs_train))
            seqs_train, ret_seq = seqs_train[idx], ret_seq[idx]
            print(f"  Augmented sequences: {seqs_train.shape}")
    else:
        print("\n[2/4] Skipping GAN (real-data mode).")

    # ── Environment & Agent ───────────────────────────────────────────────────
    print("\n[3/4] Building environment & PPO agent...")
    env    = PortfolioEnv(seqs_train, ret_seq)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_feat = seqs_train.shape[2]
    agent  = PPOAgent(n_features=n_feat, lookback=LOOKBACK, n_assets=len(TICKERS), device=device)
    print(f"  Device : {device}")
    print(f"  Params : {sum(p.numel() for p in agent.network.parameters()):,}")

    # ── Training ──────────────────────────────────────────────────────────────
    print(f"\n[4/4] Training for {PPO_TRAIN_STEPS:,} steps...")
    rollout_steps = 512
    total_steps   = 0
    update_count  = 0
    t0 = time.time()

    while total_steps < PPO_TRAIN_STEPS:
        last_val, ep_reward = run_episode(env, agent, rollout_steps)
        stats = agent.update(last_val)
        total_steps  += rollout_steps
        update_count += 1

        if update_count % 20 == 0:
            elapsed = time.time() - t0
            print(
                f"  step {total_steps:>7,} | "
                f"policy_loss {stats['policy_loss']:+.4f} | "
                f"value_loss {stats['value_loss']:.4f} | "
                f"entropy {stats['entropy']:.4f} | "
                f"elapsed {elapsed:.0f}s"
            )

    # ── Save ──────────────────────────────────────────────────────────────────
    save_path = os.path.join(MODEL_DIR, f"ppo_{mode}.pt")
    agent.save(save_path)
    print(f"\nModel saved -> {save_path}")

    # ── Quick validation on test set ──────────────────────────────────────────
    print("\n--- Validation (test set) ---")
    X_test   = X_norm[split:]
    ret_test = returns_all[split:]
    seqs_test= make_sequences(X_test, LOOKBACK)
    ret_tseq = ret_test[LOOKBACK:]

    val_env  = PortfolioEnv(seqs_test, ret_tseq)
    metrics  = evaluate(agent, val_env)
    print(f"  Sharpe     : {metrics['sharpe']:.4f}")
    print(f"  Sortino    : {metrics['sortino']:.4f}")
    print(f"  Max DD     : {metrics['max_drawdown']:.2%}")
    print(f"  Cum Return : {metrics['cum_return']:.2%}")
    return agent, metrics


def evaluate(agent: PPOAgent, env: PortfolioEnv) -> dict:
    """Run one deterministic episode and return performance metrics."""
    obs, _ = env.reset()
    done   = False
    port_values = [env.initial_cash]
    weights_hist= []

    while not done:
        with torch.no_grad():
            obs_t  = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
            mean, log_std, _ = agent.network(obs_t)
            action = mean.squeeze(0).cpu().numpy()   # deterministic
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        port_values.append(info["portfolio_value"])
        weights_hist.append(info["weights"])

    return compute_metrics(np.array(port_values), np.array(weights_hist))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["real", "gan"], default="real")
    args = parser.parse_args()
    train(args.mode)
