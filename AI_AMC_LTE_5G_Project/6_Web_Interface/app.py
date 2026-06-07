"""
app.py
------
Flask web interface for AI-Based AMC real-time MCS prediction.
Provides a REST API and interactive web UI.

Run:
    python app.py
    Visit: http://localhost:5000
"""

import os
import sys
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

# ── Add model path ─────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', '3_AI_Model_Python')
sys.path.insert(0, MODEL_DIR)

app = Flask(__name__)

# ── Load Model ─────────────────────────────────────────────────────────────
MODEL_PATH  = os.path.join(MODEL_DIR, 'amc_model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')

try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    MODEL_LOADED = True
    print("✅ Model loaded successfully")
except FileNotFoundError:
    MODEL_LOADED = False
    print("⚠️  Model not found. Run train_ann_model.py first.")

MCS_INFO = {
    0: {"label": "QPSK",    "bits": 2, "color": "#3B82F6",
        "snr_range": "0 – 5 dB",   "use_case": "Low SNR, Cell Edge"},
    1: {"label": "16-QAM",  "bits": 4, "color": "#10B981",
        "snr_range": "5 – 10 dB",  "use_case": "Medium SNR, Indoor"},
    2: {"label": "64-QAM",  "bits": 6, "color": "#F59E0B",
        "snr_range": "10 – 18 dB", "use_case": "Good SNR, Urban"},
    3: {"label": "256-QAM", "bits": 8, "color": "#EF4444",
        "snr_range": "> 18 dB",    "use_case": "Excellent SNR, LOS"},
}

def traditional_mcs(snr):
    if snr < 5:    return 0
    elif snr < 10: return 1
    elif snr < 18: return 2
    else:          return 3


@app.route('/')
def index():
    return render_template('index.html', model_loaded=MODEL_LOADED)


@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict MCS for a given SNR value."""
    data = request.get_json()
    if not data or 'snr' not in data:
        return jsonify({'error': 'Missing SNR value'}), 400

    try:
        snr = float(data['snr'])
        if not (-5 <= snr <= 35):
            return jsonify({'error': 'SNR out of range (-5 to 35 dB)'}), 400
    except (ValueError, TypeError):
        return jsonify({'error': 'Invalid SNR value'}), 400

    # ── AI Prediction ──────────────────────────────────────────────────────
    if MODEL_LOADED:
        X_scaled = scaler.transform([[snr]])
        ai_idx   = int(model.predict(X_scaled)[0])
        proba    = model.predict_proba(X_scaled)[0].tolist()
    else:
        ai_idx = traditional_mcs(snr)  # fallback
        proba  = [0.0, 0.0, 0.0, 0.0]
        proba[ai_idx] = 1.0

    # ── Traditional Prediction ─────────────────────────────────────────────
    trad_idx = traditional_mcs(snr)

    ai_info   = MCS_INFO[ai_idx]
    trad_info = MCS_INFO[trad_idx]

    # Approximate BER (theoretical)
    snr_lin = 10 ** (snr / 10)
    from scipy.special import erfc
    ber_map = {
        0: 0.5 * erfc(np.sqrt(snr_lin)),
        1: 0.375 * erfc(np.sqrt(0.1 * snr_lin)),
        2: (7/24) * erfc(np.sqrt(snr_lin / 42)),
        3: 0.4688 * erfc(np.sqrt(snr_lin / 170)),
    }

    ai_ber   = float(np.clip(ber_map[ai_idx], 1e-10, 1.0))
    trad_ber = float(np.clip(ber_map[trad_idx], 1e-10, 1.0))

    return jsonify({
        'snr': snr,
        'ai': {
            'mcs_index'     : ai_idx,
            'mcs_label'     : ai_info['label'],
            'bits_per_symbol': ai_info['bits'],
            'color'         : ai_info['color'],
            'snr_range'     : ai_info['snr_range'],
            'use_case'      : ai_info['use_case'],
            'ber'           : ai_ber,
            'throughput'    : ai_info['bits'] * (1 - ai_ber),
            'confidence'    : proba,
        },
        'traditional': {
            'mcs_index'     : trad_idx,
            'mcs_label'     : trad_info['label'],
            'bits_per_symbol': trad_info['bits'],
            'color'         : trad_info['color'],
            'ber'           : trad_ber,
            'throughput'    : trad_info['bits'] * (1 - trad_ber),
        },
        'agreement'    : ai_idx == trad_idx,
        'model_loaded' : MODEL_LOADED,
    })


@app.route('/api/sweep', methods=['GET'])
def sweep():
    """Compute metrics across full SNR range for chart rendering."""
    snr_range = np.arange(0, 25.5, 0.5).tolist()
    results   = []

    for snr in snr_range:
        snr_lin = 10 ** (snr / 10)
        from scipy.special import erfc

        if MODEL_LOADED:
            X_s    = scaler.transform([[snr]])
            ai_idx = int(model.predict(X_s)[0])
        else:
            ai_idx = traditional_mcs(snr)

        trad_idx = traditional_mcs(snr)

        ber_map = {
            0: float(np.clip(0.5 * erfc(np.sqrt(snr_lin)), 1e-10, 1)),
            1: float(np.clip(0.375 * erfc(np.sqrt(0.1*snr_lin)), 1e-10, 1)),
            2: float(np.clip((7/24)*erfc(np.sqrt(snr_lin/42)), 1e-10, 1)),
            3: float(np.clip(0.4688*erfc(np.sqrt(snr_lin/170)), 1e-10, 1)),
        }

        results.append({
            'snr'             : snr,
            'ai_mcs'          : ai_idx,
            'trad_mcs'        : trad_idx,
            'ai_ber'          : ber_map[ai_idx],
            'trad_ber'        : ber_map[trad_idx],
            'ai_throughput'   : MCS_INFO[ai_idx]['bits'] * (1 - ber_map[ai_idx]),
            'trad_throughput' : MCS_INFO[trad_idx]['bits'] * (1 - ber_map[trad_idx]),
        })

    return jsonify(results)


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_loaded': MODEL_LOADED})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
