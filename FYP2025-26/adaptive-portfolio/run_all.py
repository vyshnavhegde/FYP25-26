"""
End-to-end pipeline runner.

Steps
-----
  1. Download & preprocess data
  2. Train TimeGAN
  3. Train PPO (real-data mode)
  4. Train PPO (GAN-augmented mode)
  5. Run backtest comparison

Usage
-----
  python run_all.py
  python run_all.py --skip-gan   # skip GAN training (faster)
"""

import argparse
import subprocess
import sys
import os


def run(cmd: list):
    print(f"\n>>> {' '.join(cmd)}\n")
    result = subprocess.run(cmd, check=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-gan", action="store_true", help="Skip GAN training")
    args = parser.parse_args()

    base = os.path.dirname(__file__)
    py   = sys.executable

    # Step 1: verify data download (preprocessor does it inline)
    print("=" * 60)
    print("STEP 1 — Data download & feature engineering")
    print("=" * 60)
    run([py, os.path.join(base, "data", "preprocessor.py")])

    if not args.skip_gan:
        # Step 2: Train GAN
        print("=" * 60)
        print("STEP 2 — Train TimeGAN")
        print("=" * 60)
        run([py, os.path.join(base, "training", "train_gan.py")])

    # Step 3: Train PPO (real)
    print("=" * 60)
    print("STEP 3 — Train PPO (real data)")
    print("=" * 60)
    run([py, os.path.join(base, "training", "train_ppo.py"), "--mode", "real"])

    if not args.skip_gan:
        # Step 4: Train PPO (GAN)
        print("=" * 60)
        print("STEP 4 — Train PPO (GAN augmented)")
        print("=" * 60)
        run([py, os.path.join(base, "training", "train_ppo.py"), "--mode", "gan"])

    # Step 5: Backtest
    print("=" * 60)
    print("STEP 5 — Backtest")
    print("=" * 60)
    run([py, os.path.join(base, "backtesting", "backtest.py")])

    print("\nAll steps complete.")
    print("Launch dashboard with:  streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
