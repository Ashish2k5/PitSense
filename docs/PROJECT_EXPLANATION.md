# PROJECT_EXPLANATION.md — Plain-Language & Technical System Explanation

## 1. Plain-Language Explanation (For Reviewers, Guides & Non-Specialists)

### What problem does PitSense solve?
In Formula 1 racing, choosing the exact lap to make a pit stop is one of the most critical decisions a team makes. Pitting one lap too early or too late can cost track position, trap a driver in traffic, or waste crucial tyre grip. 

Existing academic research (such as the 2026 Springer paper *Race Strategy RL*) attempted to model pit strategy using Reinforcement Learning (DRQN) trained on proprietary Mercedes-AMG simulators. However, simulator-based methods cannot be reproduced by external researchers, rely on synthetic dynamics, and fail under extreme class imbalance.

PitSense solves this by using **100% real, publicly available Formula 1 telemetry** from the FastF1 platform. We take car sensor data — speed, throttle, brake, gear, engine RPM, and causal relative pace delta — recorded across each racing lap, cut the lap into ten 10-second segments, and predict whether that car will pit on the very next lap.

### The Research Question: Theoretical Stability vs. Real Performance
Machine learning practitioners often choose activation functions (such as ReLU, tanh, GELU, or Swish) through trial and error. PitSense introduces a principled theoretical question:
> *Can we mathematically predict the gradient stability of a recurrent neural network before training begins using Jacobian matrices and Lyapunov exponents, and does that theoretical stability ranking actually correspond to real-world pit-stop prediction performance?*

---

## 2. Technical System Explanation & Architecture

### 2.1 Telemetry Data Pipeline & The Time-Axis Alignment
For a given circuit, laps vary in duration due to tyre degradation, fuel burn, and traffic. Rather than warping data by distance, PitSense aligns telemetry along a **fixed time axis**:
1. **$T_{\max}$ record:** In `compute_tmax.py`, the slowest green-flag lap is stored separately. For Bahrain 2024, $T_{\max} = 101.458\text{ s}$ (Sargeant, lap 14). It does not set the bin grid.
2. **Fixed 10-Second Bins:** The bin count comes from the global green-flag median lap time, $96.912\text{ s}$. Ceiling that median to the next 10 seconds gives 10 bins on $0\text{–}100\text{ s}$.
3. **Tail Handling:** Laps finishing between $90\text{ s}$ and $100\text{ s}$ (such as Verstappen lap 1, lasting $97.37\text{ s}$) have their 10th bin ($90\text{–}100\text{ s}$) clipped to the actual lap duration ($7.37\text{ s}$) during interpolation. Because every valid racing lap in the Bahrain Grand Prix lasted $>90\text{ s}$, all 10 bins contain valid sensor samples, resulting in **exactly 0 NaNs across all 67,620 values ($1,127 \times 10 \times 6$)**.
4. **Channel Definitions:**
   - Raw FastF1 Channels: `Speed` (km/h), `Throttle` (0–100%), `Brake` (0/1), `nGear` (1–8), `RPM`.
   - Derived Channel: `DistanceDelta_m` (meters) — the per-bin distance gap between lap $k$ and that driver's personal fastest valid lap completed **up to and including lap $k$** (falling back to lap $k$ itself when no earlier valid benchmark exists, such as Lap 1). Inside each 10-second bin it is the reference distance in that bin minus the current lap's distance in the same bin. A positive value means the car covered less distance than the reference in that bin.

---

### 2.2 Mathematical Framework: Jacobian & Lyapunov Stability Analysis

#### Recurrent Dynamics & Orthogonal Initialization
Consider a vanilla Elman-style RNN:
$$h_t = f(\mathbf{W} h_{t-1} + U x_t + b), \quad a_t = \mathbf{W} h_{t-1} + U x_t + b$$
To isolate the non-linear activation's influence from arbitrary matrix scaling, we initialize $\mathbf{W}$ orthogonally:
$$\mathbf{W} = g \cdot \mathbf{Q}, \quad \mathbf{Q}^T \mathbf{Q} = \mathbf{I} \implies \sigma_{\max}(\mathbf{W}) = g$$

#### Step Jacobian & Theoretical Upper Bound
The step Jacobian governing gradient transmission from step $t-1$ to $t$ is:
$$\mathbf{J}_t = \frac{\partial h_t}{\partial h_{t-1}} = \text{diag}(f'(a_t)) \cdot \mathbf{W}$$
Applying the sub-multiplicative property of the spectral norm $\| \cdot \|_2$:
$$\left\| \prod_{t=1}^T \mathbf{J}_t \right\|_2 \le \prod_{t=1}^T \| \text{diag}(f'(a_t)) \|_2 \cdot \| \mathbf{W} \|_2 \le (\gamma \cdot g)^T$$
where $\gamma = \sup_{z \in \mathbb{R}} |f'(z)|$.

#### Activation Derivative Bounds
Our numerical verification proves:
- **ReLU:** $\gamma = 1.000$
- **tanh:** $\gamma = 1.000$ (at $z = 0$)
- **Swish ($\beta=1$):** $f'(z) = \sigma(z)(1 + z(1 - \sigma(z))) \implies \gamma \approx 1.0998$ at $z \approx 2.40$
- **GELU:** $f'(z) = \Phi(z) + z \phi(z) \implies \gamma \approx 1.1289$ at $z \approx \sqrt{2} \approx 1.414$

**Theoretical Worst-Case Bound Ranking ($g=1.0, T=10$):**
$$\text{GELU } (3.362) > \text{Swish } (2.590) > \tanh (1.000) == \text{ReLU } (1.000)$$

#### Standardized Empirical Measurements at Initialization
When driven by **standardized (`StandardScaler`)** telemetry trajectories ($g = 1.0, T = 10$, matching the classification benchmark preprocessing), empirical Lyapunov exponents ($\lambda_T = \frac{1}{10} \ln \max(\| \prod_{t=1}^{10} \mathbf{J}_t \|_2, 10^{-12})$) and gradient ratios ($\|\partial h_{10} / \partial h_1\|_F / \sqrt{d}$) invert the worst-case bound ranking:
- **tanh:** Retains gradient transmission best ($\lambda_{10} = -0.1746 \pm 0.0346$, GradRatio $= 0.0860$, $100\%$ active units) because standardized inputs center pre-activations near $z = 0$ where $\tanh'(0) = 1.0$.
- **ReLU:** Experiences dead-unit attenuation ($41.5\%$ active units, $\lambda_{10} = -0.3103 \pm 0.0271$, GradRatio $= 0.0151$).
- **GELU & Swish:** Spend substantial time in sub-unitary derivative regions under standardized inputs ($\lambda_{10} = -0.3513 \pm 0.0227$ and $-0.4374 \pm 0.0210$; GradRatio $= 0.0104$ and $0.0053$).

---

### 2.3 Label Definition & Event-Level Audit

#### Rule v1 vs. Rule v2
- **`label_rule_v1` (Reported / Imminent Pit):** $y_k = 1$ if car pits on lap $k$ OR lap $k+1$. This flags both the pre-pit lap and the in-lap itself, producing **84 positives ($7.45\%$)**.
- **`label_rule_v2` (Primary Research Target / Pure Next-Lap):** $y_k = 1$ strictly if a `PitInTime` event occurs during completed lap $k+1$, with features restricted strictly to telemetry through lap $k$. This produces **42 positives ($3.73\%$)**.

#### Event Reconciliation Summary
In Bahrain 2024, there are 43 physical pit stops:
- 41 stops generate standard pairs: 1 positive under $v_2$ (pre-pit lap) and 2 positives under $v_1$ (pre-pit lap + in-lap).
- Nico Hülkenberg pitted on Lap 1 after opening-lap damage. Lap 1 has no preceding lap, yielding 1 positive under $v_1$ (in-lap) and 0 under $v_2$.
- Logan Sargeant pitted on Lap 10 following electronic issues; Lap 10 was incomplete (`LapTime: NaT`) and excluded from $X$, yielding 1 positive under $v_2$ (lap 9) and 1 under $v_1$.
- Total verified positives: **84 for $v_1$**; **42 for $v_2$**.

---

### 2.4 Driver-Grouped Splitting & Imbalance Benchmarking
1. **StratifiedGroupKFold:** Data is split into 5 folds grouped strictly by driver ($0\%$ driver overlap across train and test within any fold).
2. **Train-Fold Resampling:** `StandardScaler` and `SMOTE` are fit solely on the training fold indices.
3. **Label-Shuffling Sanity Check:** Permuting test labels 100 times on fold 0 yields a shuffled PR-AUC of $0.0464 \pm 0.0319$ (matching test prevalence $0.0354$), whereas the true fold-0 model achieves $0.1723$. This sanity check verifies chance-level metric behavior under random labels (while feature causality is enforced by construction via running-best `DistanceDelta_m` $\le k$ and masking lap $k+1$).
4. **Benchmark Leaders:** Under strictly causal telemetry, **SMOTE-trained XGBoost** achieves the highest overall Macro-F1 ($0.5881 \pm 0.0086$) and Positive F1 ($0.2215 \pm 0.0161$), while **Class-Weighted LSTM** achieves the highest PR-AUC ($0.2340 \pm 0.0275$).

### 2.5 Explainability (TreeSHAP)
Fold-0 Random Forest TreeSHAP attribution (with corrected channel-summed temporal bins) demonstrates that pit predictions are primarily driven by:
1. `Speed` (Importance: $0.1434$) — speed degradation across traction and cornering zones.
2. `DistanceDelta_m` (Importance: $0.1027$) — per-bin distance gap relative to the driver's running personal benchmark lap ($\le k$).
3. `nGear` ($0.0892$), `Brake` ($0.0659$), `Throttle` ($0.0572$), and `RPM` ($0.0372$).
4. Temporal Bin 5 ($50\text{–}60\text{ s}$, Importance: $0.1218$) and Bin 8 ($80\text{–}90\text{ s}$, Importance: $0.0690$) — corresponding to mid-lap tyre stress segments and late-lap pace loss prior to pit entry.
