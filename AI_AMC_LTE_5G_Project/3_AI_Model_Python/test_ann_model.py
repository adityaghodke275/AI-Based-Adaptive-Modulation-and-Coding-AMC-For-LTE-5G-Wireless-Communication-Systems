"""
test_ann_model.py
-----------------
Loads the saved ANN model and evaluates it across a range of SNR values.
Compares AI-AMC vs Traditional AMC decisions.
Generates BER vs SNR and Throughput vs SNR plots.
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ─── Configuration ───────────────────────────────────────────────────────────
MODEL_PATH  = "amc_model.pkl"
SCALER_PATH = "scaler.pkl"
RESULTS_DIR = os.path.join("..", "5_Results")

MCS_NAMES       = {0: "QPSK", 1: "16-QAM", 2: "64-QAM", 3: "256-QAM"}
BITS_PER_SYMBOL = {0: 2, 1: 4, 2: 6, 3: 8}
COLORS = {
    "ai"          : "#1C7293",
    "traditional" : "#F96167",
    "grid"        : "#E2E8F0",
}


# ─── Traditional AMC (threshold-based) ───────────────────────────────────────
def traditional_mcs(snr: float) -> int:
    if snr < 5.0:  return 0
    elif snr < 10.0: return 1
    elif snr < 18.0: return 2
    else:            return 3


# ─── Theoretical BER Functions ───────────────────────────────────────────────
def ber_qpsk(snr_lin):
    from scipy.special import erfc
    return 0.5 * erfc(np.sqrt(snr_lin))

def ber_16qam(snr_lin):
    from scipy.special import erfc
    return 0.375 * erfc(np.sqrt(0.1 * snr_lin))

def ber_64qam(snr_lin):
    from scipy.special import erfc
    return (7/24) * erfc(np.sqrt(snr_lin / 42))

def ber_256qam(snr_lin):
    from scipy.special import erfc
    return 0.4688 * erfc(np.sqrt(snr_lin / 170))

BER_FUNC = {0: ber_qpsk, 1: ber_16qam, 2: ber_64qam, 3: ber_256qam}


def compute_ber(mcs: int, snr_db: float) -> float:
    snr_lin = 10 ** (snr_db / 10)
    ber = BER_FUNC[mcs](snr_lin)
    return float(np.clip(ber, 1e-10, 1.0))


def compute_throughput(mcs: int, ber: float) -> float:
    """Effective throughput = bits_per_symbol × (1 - BER)"""
    return BITS_PER_SYMBOL[mcs] * (1.0 - ber)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Load model ────────────────────────────────────────
    print("Loading model and scaler...")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    # ── Evaluate over SNR range ───────────────────────────
    snr_range = np.arange(0, 25.5, 0.5)
    results = []

    for snr in snr_range:
        snr_scaled    = scaler.transform([[snr]])
        ai_mcs        = int(model.predict(snr_scaled)[0])
        trad_mcs      = traditional_mcs(snr)

        ai_ber        = compute_ber(ai_mcs, snr)
        trad_ber      = compute_ber(trad_mcs, snr)

        ai_tput       = compute_throughput(ai_mcs, ai_ber)
        trad_tput     = compute_throughput(trad_mcs, trad_ber)

        results.append({
            "snr_db"         : snr,
            "ai_mcs"         : ai_mcs,
            "ai_mcs_label"   : MCS_NAMES[ai_mcs],
            "trad_mcs"       : trad_mcs,
            "trad_mcs_label" : MCS_NAMES[trad_mcs],
            "ai_ber"         : ai_ber,
            "trad_ber"       : trad_ber,
            "ai_throughput"  : ai_tput,
            "trad_throughput": trad_tput,
        })

    df = pd.DataFrame(results)

    # ── BER vs SNR Plot ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogy(df["snr_db"], df["ai_ber"],
                label="AI-Based AMC", color=COLORS["ai"], linewidth=2.5)
    ax.semilogy(df["snr_db"], df["trad_ber"],
                label="Traditional AMC", color=COLORS["traditional"],
                linewidth=2.5, linestyle="--")
    ax.set_xlabel("SNR (dB)", fontsize=13)
    ax.set_ylabel("Bit Error Rate (BER)", fontsize=13)
    ax.set_title("BER vs SNR: AI-Based AMC vs Traditional AMC", fontsize=14, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, which="both", alpha=0.4, color=COLORS["grid"])
    ax.set_xlim(0, 25)
    ax.set_ylim(1e-6, 1)
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "BER_vs_SNR_Comparison.png"), dpi=150)
    print(f"✅ BER plot saved")

    # ── Throughput vs SNR Plot ────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    ax2.plot(df["snr_db"], df["ai_throughput"],
             label="AI-Based AMC", color=COLORS["ai"], linewidth=2.5)
    ax2.plot(df["snr_db"], df["trad_throughput"],
             label="Traditional AMC", color=COLORS["traditional"],
             linewidth=2.5, linestyle="--")
    ax2.set_xlabel("SNR (dB)", fontsize=13)
    ax2.set_ylabel("Effective Throughput (bits/symbol)", fontsize=13)
    ax2.set_title("Throughput vs SNR: AI-Based AMC vs Traditional AMC",
                  fontsize=14, fontweight="bold")
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.4, color=COLORS["grid"])
    ax2.set_xlim(0, 25)
    plt.tight_layout()
    fig2.savefig(os.path.join(RESULTS_DIR, "Throughput_vs_SNR.png"), dpi=150)
    print(f"✅ Throughput plot saved")

    # ── MCS Selection Comparison ──────────────────────────
    fig3, ax3 = plt.subplots(figsize=(9, 4))
    ax3.step(df["snr_db"], df["ai_mcs"],
             label="AI MCS", color=COLORS["ai"], linewidth=2, where="post")
    ax3.step(df["snr_db"], df["trad_mcs"],
             label="Traditional MCS", color=COLORS["traditional"],
             linewidth=2, linestyle="--", where="post")
    ax3.set_xlabel("SNR (dB)", fontsize=13)
    ax3.set_ylabel("MCS Index", fontsize=13)
    ax3.set_yticks([0, 1, 2, 3])
    ax3.set_yticklabels(["QPSK", "16-QAM", "64-QAM", "256-QAM"], fontsize=11)
    ax3.set_title("MCS Selection: AI vs Traditional AMC", fontsize=14, fontweight="bold")
    ax3.legend(fontsize=12)
    ax3.grid(True, alpha=0.4, color=COLORS["grid"])
    plt.tight_layout()
    fig3.savefig(os.path.join(RESULTS_DIR, "MCS_Selection_Comparison.png"), dpi=150)
    print(f"✅ MCS comparison plot saved")

    # ── Save result summary ───────────────────────────────
    summary_path = os.path.join(RESULTS_DIR, "result_summary.txt")
    with open(summary_path, "w") as f:
        f.write("AI-Based AMC vs Traditional AMC – Result Summary\n")
        f.write("=" * 52 + "\n\n")
        avg_ai_ber   = df["ai_ber"].mean()
        avg_trad_ber = df["trad_ber"].mean()
        avg_ai_tput  = df["ai_throughput"].mean()
        avg_trad_tput= df["trad_throughput"].mean()
        f.write(f"Average BER  – AI AMC        : {avg_ai_ber:.6f}\n")
        f.write(f"Average BER  – Traditional   : {avg_trad_ber:.6f}\n")
        f.write(f"BER Improvement              : {(avg_trad_ber - avg_ai_ber)/avg_trad_ber*100:.1f}%\n\n")
        f.write(f"Avg Throughput – AI AMC      : {avg_ai_tput:.4f} bits/sym\n")
        f.write(f"Avg Throughput – Traditional : {avg_trad_tput:.4f} bits/sym\n")
        f.write(f"Throughput Gain              : {(avg_ai_tput - avg_trad_tput)/avg_trad_tput*100:.1f}%\n")
    print(f"✅ Summary saved → {summary_path}")

    print("\n✅ All evaluation complete. Check 5_Results/ directory.")


if __name__ == "__main__":
    main()
