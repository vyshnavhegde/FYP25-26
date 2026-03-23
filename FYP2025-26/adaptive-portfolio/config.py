"""Central configuration for the Adaptive Portfolio Management System."""

TICKERS = ["SPY", "QQQ", "GLD", "TLT", "BTC-USD"]
N_ASSETS = len(TICKERS)

# Data
DATA_START = "2015-01-01"
DATA_END = "2026-02-28"
LOOKBACK = 30          # timesteps fed into Transformer
TRAIN_SPLIT = 0.8

# Transformer
TRANSFORMER_D_MODEL = 64
TRANSFORMER_NHEAD = 4
TRANSFORMER_LAYERS = 2
TRANSFORMER_DIM_FF = 128
TRANSFORMER_DROPOUT = 0.1

# PPO
PPO_LR = 3e-4
PPO_GAMMA = 0.99
PPO_CLIP = 0.2
PPO_EPOCHS = 10
PPO_BATCH_SIZE = 64
PPO_ENTROPY_COEF = 0.01
PPO_VALUE_COEF = 0.5
PPO_MAX_GRAD_NORM = 0.5
PPO_TRAIN_STEPS = 200_000

# GAN
GAN_SEQ_LEN = 24
GAN_HIDDEN = 64
GAN_LAYERS = 3
GAN_LR = 1e-3
GAN_EPOCHS = 500
GAN_BATCH_SIZE = 128
GAN_SYNTHETIC_RATIO = 0.3   # fraction of training data replaced by synthetic

# Environment
INITIAL_CASH = 10_000.0
TRANSACTION_COST = 0.001     # 0.1% per trade
REWARD_SCALING = 100.0

# Reproducibility
SEED = 42

# Paths
MODEL_DIR = "saved_models"
DATA_DIR = "data/cache"
