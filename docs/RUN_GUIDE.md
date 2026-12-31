# RUN_GUIDE.md � Reproduction Guide for PitSense Research

## 1. Overview & Research Environment
This guide provides exact, step-by-step instructions to reproduce the end-to-end data pipeline, stability derivations, multi-seed cross-validation experiments, leakage audits, and explainability attributions of the PitSense research project.

### System & Dependency Requirements
- **Operating System:** Windows 10/11, Linux, or macOS
- **Python Version:** Python 3.10 to 3.13 (Verified on Python 3.13)
- **Required Libraries:**
  ```bash
  pip install torch fastf1 scikit-learn xgboost imbalanced-learn shap scipy matplotlib seaborn pandas numpy
  ```

---

## 2. Telemetry Data & Cache Setup
PitSense operates on official Formula 1 telemetry extracted via `FastF1`.
- FastF1 downloads session telemetry directly from the live timing API and Ergast/Jolpi databases.
- The raw cache is saved locally in `Final Year project testing/f1_cache/` so subsequent runs operate completely offline without internet dependencies.
- The preprocessed 20-driver Bahrain 2024 array is stored at `Final Year project testing/pitsense_ALLDRIVERS_Bahrain_2024.npz`.

---

## 3. Step-by-Step Reproduction Commands

### Step 1: Pre-Training Activation Stability Analysis
Computes theoretical supremum bounds $\gamma$, step Jacobians $J_t = \text{diag}(f'(a_t)) W$, finite-time Lyapunov exponents $\lambda_T$, and empirical gradient ratios $\|\partial h_T / \partial h_1\|_F$ at initialization across ReLU, tanh, Swish, and GELU:
```bash
python -m src.stability
```
- **Outputs Created:** `experiments/empirical_stability_measurements.json`
- **Verification:** Confirm that theoretical derivative suprema are $\gamma_{\text{GELU}} \approx 1.129$, $\gamma_{\text{Swish}} \approx 1.100$, and $\gamma_{\text{tanh}} = \gamma_{\text{ReLU}} = 1.0$.

### Step 2: Label-Shuffling Sanity Check
Runs 100 test-label permutations on fold 0 to verify that shuffled predictions collapse to the test prevalence baseline ($\approx 0.0354$, mean $0.0464 \pm 0.0319$) while the trained fold-0 model achieves PR-AUC $0.1723$ (a chance-level metric sanity check alongside 0% driver overlap):
```bash
python -m src.leakage_test
```
- **Outputs Created:** `experiments/leakage_test_results.json`

### Step 3: Multi-Seed Benchmark Evaluation
Runs the 5-seed, 5-fold StratifiedGroupKFold cross-validation benchmark across all 9 architectures (Vanilla RNN with ReLU, tanh, Swish, GELU; GRU; LSTM; 1D-CNN; Random Forest; and XGBoost) under both Class-Weighted Loss and Training-Fold SMOTE:
```bash
python -m src.evaluate
```
- **Outputs Created:** `experiments/benchmark_results_5seed.json`
- **Expected Metrics:** Macro-F1, per-class F1, PR-AUC, Precision, Recall, and confusion matrices across 5 seeds with mean $\pm$ standard deviation.

### Step 4: SHAP Explainability Attributions
Computes TreeSHAP attributions across all 6 telemetry channels and 10 temporal bins using training-fold background data:
```bash
python -m src.explainability
```
- **Outputs Created:** `experiments/shap_explanations.json`

---

## 4. Verification Checkpoints
To confirm that your run reproduced the verified project findings:
1. `X.shape == (1127, 10, 6)` with exactly 0 NaNs across 67,620 values.
2. Positive counts: `y_v1` (current or next lap) $= 84$ positives ($7.45\%$), `y_v2` (pure next lap) $= 42$ positives ($3.73\%$).
3. Zero driver overlap across train and test sets in all 5 folds.
4. SMOTE and StandardScaler fitted exclusively on training fold indices.

---

## 5. Troubleshooting & Common Issues
- **FastF1 Network Timeouts:** If FastF1 raises `ReadTimeoutError` during initial session downloads, ensure `fastf1.Cache.enable_cache('Final Year project testing/f1_cache')` is pointed to the existing cache folder.
- **ModuleNotFoundError: No module named 'src':** Run commands using `python -m src.<module_name>` from the project root rather than `python src/<module_name>.py`.
- **SMOTE k_neighbors Error:** On highly imbalanced splits with very few positives, ensure `k_neighbors = min(5, n_pos_train - 1)` so SMOTE does not exceed the positive support count.
