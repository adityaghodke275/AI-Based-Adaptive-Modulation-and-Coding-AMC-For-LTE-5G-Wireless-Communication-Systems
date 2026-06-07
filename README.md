# AI-Based Adaptive Modulation and Coding (AMC) for LTE/5G

## Project Overview

This project implements and analyses an **AI-based Adaptive Modulation and Coding (AMC)** scheme using an Artificial Neural Network (ANN), and compares its performance against Traditional AMC under simulated LTE/5G channel conditions.

---

## Project Structure

```
AI_AMC_LTE_5G_Project/
│
├── README.md
│
├── 1_Documentation/               # Project reports, IEEE proposal, diagrams
├── 2_Dataset/                     # SNR-MCS dataset generation scripts & data
├── 3_AI_Model_Python/             # ANN training, testing, prediction scripts
├── 4_MATLAB_Simulation/           # MATLAB scripts for LTE/5G simulation
├── 5_Results/                     # BER/Throughput plots and comparison tables
├── 6_Web_Interface/               # Flask web app for real-time MCS prediction
├── 7_Presentation/                # Project PPT and demo screenshots
└── 8_IEEE_Paper/                  # IEEE paper draft and final version
```

---

## Quick Start

### 1. Install Python Dependencies
```bash
cd 3_AI_Model_Python
pip install -r requirements.txt
```

### 2. Generate Dataset
```bash
cd 2_Dataset
python generate_dataset.py
```

### 3. Train the ANN Model
```bash
cd 3_AI_Model_Python
python train_ann_model.py
```

### 4. Test the Model
```bash
python test_ann_model.py
```

### 5. Run MATLAB Simulation
Open MATLAB and run:
```matlab
run('4_MATLAB_Simulation/lte5g_simulation.m')
```

### 6. Launch Web Interface
```bash
cd 6_Web_Interface
pip install -r requirements.txt
python app.py
# Visit http://localhost:5000
```

---

## Key Concepts

| Term | Description |
|------|-------------|
| AMC | Adaptive Modulation and Coding |
| ANN | Artificial Neural Network |
| MCS | Modulation and Coding Scheme |
| SNR | Signal-to-Noise Ratio |
| BER | Bit Error Rate |
| AWGN | Additive White Gaussian Noise |

## MCS Thresholds (LTE/5G Standard)

| SNR Range | Modulation | Bits/Symbol |
|-----------|-----------|-------------|
| 0 – 5 dB  | QPSK      | 2           |
| 5 – 10 dB | 16-QAM    | 4           |
| 10 – 18 dB| 64-QAM    | 6           |
| > 18 dB   | 256-QAM   | 8           |

---

## Authors
- Project based on IEEE research in AI-driven wireless communication

## References
- H. Zhang et al., "Learning Scheme for AMC in 5G NR," IEEE TVT, 2022.
- M. Sharma et al., "Robust AMC Selection in LTE using RL," IEEE GLOBECOM, 2019.
- Y. Kim et al., "AMC Using ML for Next-Gen Wireless," IEEE Access, 2021.
