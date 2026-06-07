"""
generate_dataset.py
-------------------
Generates synthetic SNR-MCS dataset for AI-based AMC training.
SNR range: 0 to 25 dB
MCS labels follow standard LTE/5G thresholds.
"""

import numpy as np
import pandas as pd
import os

# ─── MCS Thresholds (LTE/5G Standard) ──────────────────────────────────────
# SNR (dB)   → MCS Class → Modulation
#  0 – 5     →   0       → QPSK
#  5 – 10    →   1       → 16-QAM
# 10 – 18    →   2       → 64-QAM
# > 18       →   3       → 256-QAM

MCS_THRESHOLDS = [5.0, 10.0, 18.0]
MCS_LABELS     = {0: "QPSK", 1: "16-QAM", 2: "64-QAM", 3: "256-QAM"}
BITS_PER_SYMBOL = {0: 2, 1: 4, 2: 6, 3: 8}


def snr_to_mcs(snr: float) -> int:
    """Map a single SNR value to MCS class index."""
    if snr < MCS_THRESHOLDS[0]:
        return 0
    elif snr < MCS_THRESHOLDS[1]:
        return 1
    elif snr < MCS_THRESHOLDS[2]:
        return 2
    else:
        return 3


def generate_dataset(
    n_samples: int = 5000,
    snr_min: float = 0.0,
    snr_max: float = 25.0,
    noise_std: float = 0.5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic SNR → MCS dataset with slight Gaussian noise
    to simulate real-world SNR estimation error.

    Parameters
    ----------
    n_samples   : Total number of samples
    snr_min     : Minimum SNR in dB
    snr_max     : Maximum SNR in dB
    noise_std   : Std-dev of Gaussian noise added to SNR
    random_seed : For reproducibility

    Returns
    -------
    pd.DataFrame with columns: snr_db, mcs_index, mcs_label, bits_per_symbol
    """
    rng = np.random.default_rng(random_seed)

    # Raw (clean) SNR values uniformly distributed
    snr_clean = rng.uniform(snr_min, snr_max, n_samples)

    # Add estimation noise (simulates real channel estimation error)
    snr_noisy = snr_clean + rng.normal(0, noise_std, n_samples)
    snr_noisy = np.clip(snr_noisy, snr_min, snr_max)

    # Label using clean SNR (ground truth), predict with noisy
    mcs_index = np.array([snr_to_mcs(s) for s in snr_clean])

    df = pd.DataFrame({
        "snr_db"        : np.round(snr_noisy, 4),
        "snr_clean_db"  : np.round(snr_clean, 4),
        "mcs_index"     : mcs_index,
        "mcs_label"     : [MCS_LABELS[m] for m in mcs_index],
        "bits_per_symbol": [BITS_PER_SYMBOL[m] for m in mcs_index],
    })

    return df.sort_values("snr_db").reset_index(drop=True)


def main():
    print("=" * 50)
    print("  SNR-MCS Dataset Generator")
    print("=" * 50)

    df = generate_dataset(n_samples=5000)

    # ── Save CSV ──────────────────────────────────────
    out_path = os.path.join(os.path.dirname(__file__), "snr_mcs_dataset.csv")
    df.to_csv(out_path, index=False)
    print(f"\n✅ Dataset saved → {out_path}")
    print(f"   Total samples  : {len(df)}")

    # ── Class distribution ────────────────────────────
    print("\n📊 Class Distribution:")
    dist = df.groupby(["mcs_index", "mcs_label"]).size().reset_index(name="count")
    for _, row in dist.iterrows():
        pct = row["count"] / len(df) * 100
        print(f"   Class {row['mcs_index']} ({row['mcs_label']:>8}): "
              f"{row['count']:4d} samples  ({pct:.1f}%)")

    # ── Summary statistics ────────────────────────────
    print("\n📈 SNR Statistics:")
    print(f"   Min  : {df['snr_db'].min():.2f} dB")
    print(f"   Max  : {df['snr_db'].max():.2f} dB")
    print(f"   Mean : {df['snr_db'].mean():.2f} dB")
    print(f"   Std  : {df['snr_db'].std():.2f} dB")
    print()


if __name__ == "__main__":
    main()
