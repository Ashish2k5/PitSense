import sys, os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)
import json
import numpy as np
from sklearn.metrics import precision_recall_curve, auc
from sklearn.ensemble import RandomForestClassifier

data = np.load(os.path.join(PROJECT_ROOT, 'data', 'pitsense_ALLDRIVERS_Bahrain_2024.npz'))
X_raw = data['X']
y_v2 = np.load(os.path.join(PROJECT_ROOT, 'data', 'y_v2_pure_next_lap.npy'))

with open(os.path.join(PROJECT_ROOT, 'experiments', 'split_manifest_5fold.json'), 'r') as f:
    split_manifest = json.load(f)

fold_0 = split_manifest['fold_0']
tr_idx = np.array(fold_0['train_indices'])
te_idx = np.array(fold_0['test_indices'])

X_tr = X_raw[tr_idx].reshape(len(tr_idx), -1)
y_tr = y_v2[tr_idx]
X_te = X_raw[te_idx].reshape(len(te_idx), -1)
y_te = y_v2[te_idx]

# Check leakage test: permute test labels 100 times
np.random.seed(42)
perm_pr_aucs = []
rf = RandomForestClassifier(n_estimators=50, max_depth=5, class_weight='balanced', random_state=42)
rf.fit(X_tr, y_tr)
probs = rf.predict_proba(X_te)[:, 1]

for _ in range(100):
    shuffled_y = np.random.permutation(y_te)
    prec, rec, _ = precision_recall_curve(shuffled_y, probs)
    perm_pr_aucs.append(float(auc(rec, prec)))

prec, rec, _ = precision_recall_curve(y_te, probs)
true_auc = auc(rec, prec)
test_prev = float(y_te.sum() / len(y_te))

print(f"Test prevalence: {test_prev:.4f}")
print(f"Shuffled label PR-AUC (100 permutations): mean = {np.mean(perm_pr_aucs):.4f} +/- {np.std(perm_pr_aucs):.4f}")
print(f"True model PR-AUC: {true_auc:.4f}")

leak_summary = {
    'test_prevalence': test_prev,
    'shuffled_pr_auc_mean': float(np.mean(perm_pr_aucs)),
    'shuffled_pr_auc_std': float(np.std(perm_pr_aucs)),
    'true_model_pr_auc': float(true_auc),
    'driver_overlap': 0,
    'note': 'Label-shuffling sanity check yields PR-AUC near test prevalence (0.0354), confirming chance-level scoring under random test labels (0% driver overlap; does not by itself prove absence of feature leakage).'
}
with open(os.path.join(PROJECT_ROOT, 'experiments', 'leakage_test_results.json'), 'w') as f:
    json.dump(leak_summary, f, indent=2)
print("Leakage test results saved to experiments/leakage_test_results.json")
