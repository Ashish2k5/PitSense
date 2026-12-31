# PitSense

**Pit-Stop Prediction & Recurrent Stability Analysis on Formula 1 Telemetry**

PitSense is a final-year research project investigating next-lap pit-stop prediction from multi-channel Formula 1 telemetry (2024 Bahrain Grand Prix, all 20 drivers) using a driver-grouped cross-validation pipeline with training-fold-only scaling and SMOTE. It combines:

- **Pre-training activation stability analysis** across `ReLU`, `tanh`, `Swish`, and `GELU` Vanilla RNNs using step Jacobians, finite-time Lyapunov exponents ($\lambda_T$), and derivative supremum bounds ($\gamma$).
- **Controlled 5-seed, 5-fold benchmark** comparing 9 model variants (Vanilla RNNs with 4 activations, GRU, LSTM, 1D-CNN, Random Forest, and XGBoost) under both **class-weighted loss** and **training-fold SMOTE**.
- **Leakage sanity check** (100-permutation label-shuffling test with 0% driver overlap across folds).
- **Explainability** via TreeSHAP attributions across telemetry channels and temporal bins.

---

## Pipeline Overview

![PitSense Pipeline](figures/fig_4_1_pipeline.png)

## Dataset

Preprocessed from official Formula 1 timing and telemetry via [FastF1](https://docs.fastf1.dev/) for the **2024 Bahrain Grand Prix** (all 20 drivers):

| Item | Details |
| :--- | :--- |
| Input tensor (`data/pitsense_ALLDRIVERS_Bahrain_2024.npz`) | Shape `(1127, 10, 6)` — 1,127 laps × 10 temporal bins × 6 channels |
| Telemetry channels | `Speed`, `Throttle`, `Brake`, `nGear`, `RPM`, `DistanceDelta_m` |
| Target labels (`data/y_v2_pure_next_lap.npy`) | Binary pure next-lap pit indicator (`42` positives / `1127`, prevalence `3.73%`) |
| Cross-validation split (`experiments/split_manifest_5fold.json`) | 5-fold driver-grouped CV (`0%` driver overlap between train and test) |

`StandardScaler` and `SMOTE` are fitted strictly on training-fold indices inside every fold.

---

## Repository Structure

```text
PitSense/
├── data/
│   ├── pitsense_ALLDRIVERS_Bahrain_2024.npz   # Preprocessed (1127, 10, 6) telemetry windows
│   ├── y_v2_pure_next_lap.npy                 # Pure next-lap binary pit labels
│   └── haas_bahrain_2023.csv                  # Exploratory telemetry sample
├── src/
│   ├── __init__.py
│   ├── models.py                              # VanillaRNN, GRU, LSTM, 1D-CNN architectures
│   ├── stability.py                           # Lyapunov & Jacobian stability analysis
│   ├── evaluate.py                            # 5-seed, 5-fold benchmark runner
│   ├── leakage_test.py                        # 100-permutation label-shuffling sanity check
│   └── explainability.py                      # TreeSHAP global & local attributions
├── experiments/
│   ├── benchmark_results_5seed.json           # Full 5-seed benchmark metrics
│   ├── empirical_stability_measurements.json  # Stability measurements across g ∈ {0.8, 1.0, 1.2}
│   ├── leakage_test_results.json              # Label-shuffling check results
│   ├── pit_event_reconciliation.csv           # Pit event alignment table
│   ├── pre_training_stability.json            # Pre-training stability summary
│   ├── shap_explanations.json                 # TreeSHAP channel/bin importances & cases
│   └── split_manifest_5fold.json              # Reproducible 5-fold driver-grouped split
├── scripts/
│   ├── build_dataset_all_drivers.py           # 20-driver FastF1 extraction (y_v1: 84 positives)
│   ├── build_next_lap_labels.py               # Rebuilds y_v2 pure next-lap labels (42 positives)
│   ├── build_cnn_dataset.py                   # Single-driver (VER only) extraction prototype
│   ├── compute_tmax.py                        # Reference lap duration helper
│   ├── CNN_skele.py                           # Early 1D-CNN prototype
│   └── regenerate_figures.py                  # Report figure generation script
├── docs/
│   ├── RUN_GUIDE.md                           # Detailed reproduction guide
│   └── PROJECT_EXPLANATION.md                 # Project walkthrough & notes
├── figures/                                   # Pipeline, binning, stability, benchmark & SHAP plots
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Quick Start

### 1. Clone and install dependencies

```bash
git clone https://github.com/Ashish2k5/PitSense.git
cd PitSense
pip install -r requirements.txt
```

> Tested on Python 3.10–3.13.

### 2. Rebuild pure next-lap labels (optional)

`data/y_v2_pure_next_lap.npy` is already included, and can be regenerated deterministically from `data/pitsense_ALLDRIVERS_Bahrain_2024.npz` and `experiments/pit_event_reconciliation.csv`:

```bash
python scripts/build_next_lap_labels.py
```

### 3. Run the experiments

Run all modules from the repository root using `python -m`:

```bash
# 1. Pre-training activation stability analysis
python -m src.stability

# 2. Label-shuffling leakage sanity check (Fold 0, 100 permutations)
python -m src.leakage_test

# 3. 5-seed, 5-fold benchmark across all 9 models & 2 imbalance strategies
python -m src.evaluate

# 4. TreeSHAP explainability attributions (Fold 0)
python -m src.explainability
```

Each command saves its JSON output to `experiments/`.

---

## Benchmark Summary (5 Seeds × 5 Folds)

Results from `experiments/benchmark_results_5seed.json` (mean ± std across seeds `[42, 101, 2024, 7, 999]`):

| Model | Strategy | Macro-F1 | F1 (Pit) | PR-AUC | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Constant No-Pit Baseline | — | 0.4905 | 0.0000 | 0.0373 | — | 0.0000 |
| Vanilla RNN (`ReLU`) | Class Weight | 0.4885 ± 0.0189 | 0.1571 ± 0.0174 | 0.1554 ± 0.0339 | 0.0922 | 0.6456 |
| Vanilla RNN (`ReLU`) | SMOTE | 0.5460 ± 0.0322 | 0.1443 ± 0.0589 | 0.1286 ± 0.0294 | 0.1171 | 0.2250 |
| Vanilla RNN (`tanh`) | Class Weight | 0.4883 ± 0.0173 | 0.1599 ± 0.0114 | 0.1855 ± 0.0347 | 0.0943 | 0.6578 |
| Vanilla RNN (`tanh`) | SMOTE | 0.5558 ± 0.0165 | 0.1672 ± 0.0353 | 0.1159 ± 0.0249 | 0.1293 | 0.2706 |
| Vanilla RNN (`Swish`) | Class Weight | 0.4954 ± 0.0213 | 0.1585 ± 0.0200 | 0.1611 ± 0.0279 | 0.0945 | 0.5944 |
| Vanilla RNN (`Swish`) | SMOTE | 0.5520 ± 0.0218 | 0.1597 ± 0.0428 | 0.1228 ± 0.0204 | 0.1348 | 0.2544 |
| Vanilla RNN (`GELU`) | Class Weight | 0.5019 ± 0.0107 | 0.1618 ± 0.0122 | 0.1766 ± 0.0410 | 0.0973 | 0.5833 |
| Vanilla RNN (`GELU`) | SMOTE | 0.5411 ± 0.0191 | 0.1358 ± 0.0372 | 0.1243 ± 0.0409 | 0.1153 | 0.2183 |
| GRU | Class Weight | 0.5180 ± 0.0208 | 0.1771 ± 0.0166 | 0.2113 ± 0.0154 | 0.1063 | 0.6183 |
| GRU | SMOTE | 0.5736 ± 0.0139 | 0.2078 ± 0.0226 | 0.1531 ± 0.0264 | 0.1490 | 0.3794 |
| LSTM | Class Weight | 0.5085 ± 0.0163 | 0.1700 ± 0.0137 | **0.2340 ± 0.0275** | 0.1025 | 0.6322 |
| LSTM | SMOTE | 0.5740 ± 0.0189 | 0.2130 ± 0.0305 | 0.1657 ± 0.0236 | 0.1939 | 0.4106 |
| 1D-CNN (`ReLU`) | Class Weight | 0.5200 ± 0.0164 | 0.1825 ± 0.0109 | 0.1724 ± 0.0225 | 0.1237 | 0.6111 |
| 1D-CNN (`ReLU`) | SMOTE | 0.5502 ± 0.0161 | 0.1534 ± 0.0293 | 0.1598 ± 0.0241 | 0.1424 | 0.2644 |
| Random Forest | Class Weight | 0.5643 ± 0.0062 | 0.1910 ± 0.0114 | 0.1855 ± 0.0149 | 0.1497 | 0.3594 |
| Random Forest | SMOTE | 0.5625 ± 0.0063 | 0.1983 ± 0.0110 | 0.1613 ± 0.0206 | 0.1326 | 0.4406 |
| XGBoost | Class Weight | 0.5779 ± 0.0000 | 0.1886 ± 0.0000 | 0.2016 ± 0.0000 | 0.2008 | 0.1889 |
| XGBoost | SMOTE | **0.5881 ± 0.0086** | **0.2215 ± 0.0161** | 0.1568 ± 0.0117 | 0.1684 | 0.3461 |

### Key Takeaways

- **Highest PR-AUC:** `LSTM` with class-weighted loss (`0.2340 ± 0.0275`, over 6× the constant baseline prevalence of `0.0373`).
- **Highest Macro-F1 & Pit-Class F1:** `XGBoost` with training-fold SMOTE (`Macro-F1: 0.5881 ± 0.0086`, `F1-Pos: 0.2215 ± 0.0161`).
- **Label-shuffling sanity check (Fold 0):** Test prevalence `0.0354`; 100 shuffled-label permutations yield mean PR-AUC `0.0464 ± 0.0319` vs. trained model PR-AUC `0.1723` (`0%` driver overlap).
- **Top SHAP channels (Fold 0, Random Forest):** `Speed` (`0.1434`), `DistanceDelta_m` (`0.1027`), and `nGear` (`0.0892`), with the strongest temporal contribution in `Bin_5` (50–60 s, `0.1218`).

![Benchmark Comparison](figures/fig_5_2_benchmark.png)

---

## Limitations & Validation Scope

- **Label-shuffling test scope:** Permuting test labels only verifies chance-level scoring under randomized targets; as noted in `src/leakage_test.py`, it does not by itself prove the absence of feature leakage.
- **Single-race evaluation:** All 20 drivers are from a single race (the 2024 Bahrain Grand Prix). While driver-grouped splits prevent the same driver from appearing in both train and test, both splits still share the same race conditions (track evolution, temperature, safety-car/VSC state, and strategy dynamics). Cross-race generalization has not been evaluated.
- **Label definitions:** `scripts/build_dataset_all_drivers.py` outputs `y` (`y_v1`, "this lap or next lap", 84 positives). The benchmark results use `data/y_v2_pure_next_lap.npy` (42 pure next-lap positives), reconstructed by `scripts/build_next_lap_labels.py` via `experiments/pit_event_reconciliation.csv`.

---

## Documentation

- [Reproduction Run Guide](docs/RUN_GUIDE.md)
- [Project Explanation](docs/PROJECT_EXPLANATION.md)

*(Report and paper PDFs are omitted from the public repository to avoid exposing personal/student details.)*

## License

This project is released under the [MIT License](LICENSE).
