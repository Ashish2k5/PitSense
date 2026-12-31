import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['axes.edgecolor'] = '#222222'
plt.rcParams['axes.linewidth'] = 1.0

os.makedirs('report_assets', exist_ok=True)

# ==========================================================
# 1. Regenerate Figure 4.1: Pipeline Diagram (clean padding)
# ==========================================================
fig, ax = plt.subplots(figsize=(12, 6), dpi=220)
ax.set_xlim(0, 12)
ax.set_ylim(0, 6)
ax.axis('off')

boxes = [
    (0.4, 3.6, 3.3, 1.7, "FastF1 Open Telemetry\n2024 Bahrain GP (20 Drivers, 1,127 Laps)"),
    (4.35, 3.6, 3.3, 1.7, "Causal Alignment & Binning\n10 fixed 10s bins, Running-best\nDistanceDelta_m, 0 NaNs (1,127 x 10 x 6)"),
    (8.3, 3.6, 3.3, 1.7, "Causal Label Reconciliation\ny_k = 1 iff pit in lap k+1\n42 positive events (3.73%)"),
    (8.3, 0.7, 3.3, 1.7, "Model Benchmark & TreeSHAP\n9 Architectures x 5 Seeds\nAttribution (Speed & DistanceDelta_m)"),
    (4.35, 0.7, 3.3, 1.7, "Driver-Grouped 5-Fold CV\n4 test drivers/fold (0% driver overlap)\nClass-Weighted & SMOTE Regimes"),
    (0.4, 0.7, 3.3, 1.7, "Pre-Training Stability Analysis\nJacobian J_t = diag(f'(a_t)) W\nLyapunov Exponent (g = 0.8, 1.0, 1.2)")
]

for x, y, w, h, txt in boxes:
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        linewidth=2.0, edgecolor='#1f4e78', facecolor='#f4f7fa'
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=10.5, color='#111111', linespacing=1.35)

arrow_kw = dict(arrowstyle='->', lw=2.0, color='#1f4e78', mutation_scale=16)
# Top row left -> mid -> right
ax.annotate('', xy=(4.27, 4.45), xytext=(3.78, 4.45), arrowprops=arrow_kw)
ax.annotate('', xy=(8.22, 4.45), xytext=(7.73, 4.45), arrowprops=arrow_kw)
# Right top -> bottom
ax.annotate('', xy=(9.95, 2.48), xytext=(9.95, 3.52), arrowprops=arrow_kw)
# Bottom row right -> mid -> left
ax.annotate('', xy=(7.73, 1.55), xytext=(8.22, 1.55), arrowprops=arrow_kw)
ax.annotate('', xy=(3.78, 1.55), xytext=(4.27, 1.55), arrowprops=arrow_kw)

plt.tight_layout(pad=0.3)
plt.savefig('report_assets/fig_4_1_pipeline.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close()

# ==========================================================
# 2. Regenerate Figure 5.1: Stability vs Gain
# ==========================================================
with open('experiments/empirical_stability_measurements.json', 'r') as f:
    stab = json.load(f)

g_vals = [0.8, 1.0, 1.2]
g_keys = ['g_0.8', 'g_1.0', 'g_1.2']
acts = [('tanh', 'TANH', 'o', '#1f77b4'),
        ('relu', 'RELU', 's', '#ff7f0e'),
        ('gelu', 'GELU', '^', '#2ca02c'),
        ('swish', 'SWISH', 'D', '#d62728')]

fig, ax = plt.subplots(figsize=(8.2, 4.3), dpi=220)
for key, label, marker, color in acts:
    means = [stab[key][gk]['empirical_mean_lambda_T'] for gk in g_keys]
    stds = [stab[key][gk]['empirical_std_lambda_T'] for gk in g_keys]
    ax.errorbar(g_vals, means, yerr=stds, label=label, marker=marker, color=color,
                linewidth=2.0, markersize=7.5, capsize=5, elinewidth=1.5, capthick=1.5)

ax.axhline(0.0, color='#666666', linestyle=':', linewidth=1.2)
ax.set_xticks(g_vals)
ax.set_xticklabels(['0.8', '1.0', '1.2'], fontsize=11)
ax.tick_params(axis='y', labelsize=11)
ax.set_xlabel('Recurrent Weight Spectral Gain (g)', fontsize=11.5)
ax.set_ylabel(r'Finite-Time Lyapunov Exponent $\lambda_{10}$', fontsize=11.5)
ax.set_title('Empirical Lyapunov Exponents vs Gain at Initialization (T=10)', fontsize=12.5, fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.45)
ax.legend(loc='lower right', frameon=True, fontsize=10)
plt.tight_layout()
plt.savefig('report_assets/fig_5_1_stability.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close()

# ==========================================================
# 3. Regenerate Figure 5.2: Nine-Model Benchmark
# ==========================================================
with open('experiments/benchmark_results_5seed.json', 'r') as f:
    bench = json.load(f)

model_order = [
    ('rnn_relu', 'RNN-ReLU'),
    ('rnn_tanh', 'RNN-Tanh'),
    ('rnn_swish', 'RNN-Swish'),
    ('rnn_gelu', 'RNN-GELU'),
    ('gru', 'GRU'),
    ('lstm', 'LSTM'),
    ('cnn_relu', '1D-CNN'),
    ('rf', 'Random Forest'),
    ('xgb', 'XGBoost'),
]

x = np.arange(len(model_order))
width = 0.36

cw_f1 = [bench[k]['class_weight']['macro_f1_mean'] for k, _ in model_order]
cw_f1_s = [bench[k]['class_weight']['macro_f1_std'] for k, _ in model_order]
sm_f1 = [bench[k]['smote']['macro_f1_mean'] for k, _ in model_order]
sm_f1_s = [bench[k]['smote']['macro_f1_std'] for k, _ in model_order]

cw_pr = [bench[k]['class_weight']['pr_auc_mean'] for k, _ in model_order]
cw_pr_s = [bench[k]['class_weight']['pr_auc_std'] for k, _ in model_order]
sm_pr = [bench[k]['smote']['pr_auc_mean'] for k, _ in model_order]
sm_pr_s = [bench[k]['smote']['pr_auc_std'] for k, _ in model_order]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=220)

ax1.bar(x - width/2, cw_f1, width, yerr=cw_f1_s, label='Class-Weighted', color='#1f4e78', capsize=3.5, error_kw={'lw': 1.2})
ax1.bar(x + width/2, sm_f1, width, yerr=sm_f1_s, label='SMOTE', color='#ef7f1a', capsize=3.5, error_kw={'lw': 1.2})
ax1.set_ylim(0.35, 0.65)
ax1.set_xticks(x)
ax1.set_xticklabels([lbl for _, lbl in model_order], rotation=35, ha='right', fontsize=9.5)
ax1.set_ylabel('Macro-F1 Score', fontsize=11)
ax1.set_title('Macro-F1 Across Architectures', fontsize=12, fontweight='bold')
ax1.grid(axis='y', linestyle='--', alpha=0.45)
ax1.legend(loc='upper left', fontsize=9.5)

ax2.bar(x - width/2, cw_pr, width, yerr=cw_pr_s, label='Class-Weighted', color='#1f4e78', capsize=3.5, error_kw={'lw': 1.2})
ax2.bar(x + width/2, sm_pr, width, yerr=sm_pr_s, label='SMOTE', color='#ef7f1a', capsize=3.5, error_kw={'lw': 1.2})
ax2.set_ylim(0.0, 0.30)
ax2.set_xticks(x)
ax2.set_xticklabels([lbl for _, lbl in model_order], rotation=35, ha='right', fontsize=9.5)
ax2.set_ylabel('PR-AUC Score', fontsize=11)
ax2.set_title('PR-AUC Across Architectures', fontsize=12, fontweight='bold')
ax2.grid(axis='y', linestyle='--', alpha=0.45)
ax2.legend(loc='upper right', fontsize=9.5)

plt.tight_layout()
plt.savefig('report_assets/fig_5_2_benchmark.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close()

# ==========================================================
# 4. Regenerate Figure 5.3: SHAP Global Channel Importance
# ==========================================================
with open('experiments/shap_explanations.json', 'r') as f:
    shap_data = json.load(f)

ch_imp = shap_data['global_channel_importance']
sorted_items = sorted(ch_imp.items(), key=lambda kv: kv[1])  # ascending for horizontal barh
names = [k for k, _ in sorted_items]
vals = [v for _, v in sorted_items]

fig, ax = plt.subplots(figsize=(8.0, 3.8), dpi=220)
y_pos = np.arange(len(names))
ax.barh(y_pos, vals, height=0.55, color='#1f4e78')
ax.set_yticks(y_pos)
ax.set_yticklabels(names, fontsize=10.5)
ax.set_xlim(0, max(vals) * 1.22)
ax.set_xlabel('Mean |TreeSHAP Value| (Summed across 10 Bins)', fontsize=10.5)
ax.set_title('Global Channel Importance for Pit Entry Prediction (Fold 0 RF)', fontsize=11.5, fontweight='bold')
ax.grid(axis='x', linestyle='--', alpha=0.45)

for yi, v in zip(y_pos, vals):
    ax.text(v + max(vals) * 0.02, yi, f'{v:.4f}', va='center', ha='left', fontsize=9.5)

plt.tight_layout()
plt.savefig('report_assets/fig_5_3_shap.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close()

print("Regenerated fig_4_1_pipeline.png, fig_5_1_stability.png, fig_5_2_benchmark.png, fig_5_3_shap.png successfully!")
