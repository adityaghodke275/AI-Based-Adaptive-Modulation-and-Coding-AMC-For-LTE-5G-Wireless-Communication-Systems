"""
predict_mcs.py
--------------
Lightweight prediction interface for MATLAB-Python integration.
Accepts SNR input via command-line argument or stdin.
Outputs MCS index as plain integer (for easy MATLAB parsing).

Usage:
    python predict_mcs.py 12.5        # predict for SNR = 12.5 dB
    python predict_mcs.py             # interactive mode
"""

import sys
import os
import pickle

MODEL_PATH  = os.path.join(os.path.dirname(__file__), "amc_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "scaler.pkl")

MCS_NAMES       = {0: "QPSK", 1: "16-QAM", 2: "64-QAM", 3: "256-QAM"}
BITS_PER_SYMBOL = {0: 2, 1: 4, 2: 6, 3: 8}

# Load once at module level (for efficiency when called repeatedly)
with open(MODEL_PATH, "rb") as f:
    _model = pickle.load(f)
with open(SCALER_PATH, "rb") as f:
    _scaler = pickle.load(f)


def predict(snr_db: float) -> dict:
    """
    Predict MCS for a given SNR value.

    Parameters
    ----------
    snr_db : float — SNR in dB

    Returns
    -------
    dict with keys: mcs_index, mcs_label, bits_per_symbol
    """
    X_scaled = _scaler.transform([[float(snr_db)]])
    mcs_index = int(_model.predict(X_scaled)[0])
    proba     = _model.predict_proba(X_scaled)[0]

    return {
        "snr_db"        : snr_db,
        "mcs_index"     : mcs_index,
        "mcs_label"     : MCS_NAMES[mcs_index],
        "bits_per_symbol": BITS_PER_SYMBOL[mcs_index],
        "confidence"    : float(proba[mcs_index]),
    }


def predict_batch(snr_list: list) -> list:
    """Predict MCS for a list of SNR values."""
    return [predict(s) for s in snr_list]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Command-line mode: python predict_mcs.py <snr_value>
        try:
            snr = float(sys.argv[1])
            result = predict(snr)
            # Output just the MCS index for MATLAB compatibility
            print(result["mcs_index"])
        except ValueError:
            print("Error: SNR must be a numeric value", file=sys.stderr)
            sys.exit(1)
    else:
        # Interactive mode
        print("AI-AMC MCS Predictor — Interactive Mode")
        print("Type 'quit' to exit.\n")
        while True:
            raw = input("Enter SNR (dB): ").strip()
            if raw.lower() in ("quit", "exit", "q"):
                break
            try:
                snr = float(raw)
                r = predict(snr)
                print(f"  SNR = {r['snr_db']:.1f} dB  →  "
                      f"MCS {r['mcs_index']} ({r['mcs_label']})  |  "
                      f"{r['bits_per_symbol']} bits/sym  |  "
                      f"Confidence: {r['confidence']*100:.1f}%")
            except ValueError:
                print("  ⚠️  Invalid input. Please enter a number.")
