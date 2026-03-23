"""
Train the TimeGAN on real financial sequences.

Usage
-----
  python training/train_gan.py
"""

import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import (
    GAN_SEQ_LEN, GAN_EPOCHS, GAN_BATCH_SIZE, MODEL_DIR,
    TRAIN_SPLIT, SEED,
)
from data.downloader import download_data, align_data
from data.preprocessor import build_feature_matrix, normalize_features, train_test_split_idx
from models.gan import TimeGAN


def make_gan_sequences(X_norm: np.ndarray, seq_len: int) -> np.ndarray:
    """Slide a window of seq_len over the feature matrix."""
    seqs = []
    for i in range(seq_len, len(X_norm)):
        seqs.append(X_norm[i - seq_len : i])
    return np.array(seqs, dtype=np.float32)


def main():
    np.random.seed(SEED)

    print("=== Loading data ===")
    raw      = download_data()
    combined = align_data(raw)
    X, names, dates = build_feature_matrix(combined)
    split    = train_test_split_idx(len(X))
    X_norm, scaler = normalize_features(X, split)

    # Use only training portion
    X_train = X_norm[:split]
    seqs    = make_gan_sequences(X_train, GAN_SEQ_LEN)
    print(f"GAN training sequences: {seqs.shape}")

    n_features = seqs.shape[2]
    device     = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    print(f"Device: {device}")

    gan = TimeGAN(n_features=n_features, seq_len=GAN_SEQ_LEN, device=device)

    print("=== Training GAN ===")
    gan.train(seqs, epochs=GAN_EPOCHS, batch_size=GAN_BATCH_SIZE, verbose=True)

    save_path = os.path.join(MODEL_DIR, "timegan.pt")
    gan.save(save_path)
    print(f"GAN saved -> {save_path}")

    # Quick sanity check
    synthetic = gan.generate(100)
    print(f"Generated synthetic sequences: {synthetic.shape}")
    print(f"  Real mean: {seqs.mean():.4f}, std: {seqs.std():.4f}")
    print(f"  Fake mean: {synthetic.mean():.4f}, std: {synthetic.std():.4f}")


if __name__ == "__main__":
    main()
