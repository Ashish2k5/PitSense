import sys, os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)
import json
import numpy as np
import shap
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from src.models import VanillaRNN

def compute_shap_explanations():
    data = np.load(os.path.join(PROJECT_ROOT, 'data', 'pitsense_ALLDRIVERS_Bahrain_2024.npz'))
    X_raw = data['X'] # (1127, 10, 6)
    y_raw = np.load(os.path.join(PROJECT_ROOT, 'data', 'y_v2_pure_next_lap.npy')) # (1127,)
    feature_names = data['feature_names'] # ['Speed', 'Throttle', 'Brake', 'nGear', 'RPM', 'DistanceDelta_m']
    
    with open(os.path.join(PROJECT_ROOT, 'experiments', 'split_manifest_5fold.json'), 'r') as f:
        split_manifest = json.load(f)
        
    fold_0 = split_manifest['fold_0']
    tr_idx = np.array(fold_0['train_indices'])
    te_idx = np.array(fold_0['test_indices'])
    
    X_tr_raw = X_raw[tr_idx]
    y_tr = y_raw[tr_idx]
    X_te_raw = X_raw[te_idx]
    y_te = y_raw[te_idx]
    
    scaler = StandardScaler()
    N_tr, T, C = X_tr_raw.shape
    N_te, _, _ = X_te_raw.shape
    X_tr_scaled = scaler.fit_transform(X_tr_raw.reshape(-1, C)).reshape(N_tr, T, C)
    X_te_scaled = scaler.transform(X_te_raw.reshape(-1, C)).reshape(N_te, T, C)
    
    # 1. TreeSHAP with Random Forest on flattened features
    # Map feature names: Channel_Bin_t
    flat_feature_names = [f"{ch}_Bin{b}" for b in range(10) for ch in feature_names]
    X_tr_flat = X_tr_scaled.reshape(N_tr, -1)
    X_te_flat = X_te_scaled.reshape(N_te, -1)
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42)
    rf.fit(X_tr_flat, y_tr)
    
    explainer_rf = shap.TreeExplainer(rf)
    shap_vals_rf = explainer_rf.shap_values(X_te_flat)
    
    # If binary classification returns list [shap_neg, shap_pos] or array (N, features, 2)
    if isinstance(shap_vals_rf, list):
        pos_shap = shap_vals_rf[1]
    elif len(shap_vals_rf.shape) == 3:
        pos_shap = shap_vals_rf[:, :, 1]
    else:
        pos_shap = shap_vals_rf
        
    # Global channel importance (summing mean abs shap across 10 bins)
    mean_abs_shap = np.mean(np.abs(pos_shap), axis=0) # (60,)
    channel_importance = {}
    for c_idx, ch in enumerate(feature_names):
        # indices where feature corresponds to channel c_idx
        ch_indices = [b * 6 + c_idx for b in range(10)]
        channel_importance[str(ch)] = float(np.sum(mean_abs_shap[ch_indices]))
        
    # Temporal bin importance (summing across 6 channels)
    bin_importance = {}
    for b in range(10):
        b_indices = [b * 6 + c for c in range(6)]
        bin_importance[f"Bin_{b}_{b*10}-{(b+1)*10}s"] = float(np.sum(mean_abs_shap[b_indices]))
        
    # Worked True Positive and False Positive examples
    test_probs = rf.predict_proba(X_te_flat)[:, 1]
    tp_indices = np.where((y_te == 1) & (test_probs >= 0.5))[0]
    fp_indices = np.where((y_te == 0) & (test_probs >= 0.5))[0]
    
    examples = {
        'true_positive_example': None,
        'false_positive_example': None
    }
    
    if len(tp_indices) > 0:
        tp_i = int(tp_indices[0])
        top_feats = np.argsort(pos_shap[tp_i])[::-1][:5]
        examples['true_positive_example'] = {
            'test_idx': tp_i,
            'prob': float(test_probs[tp_i]),
            'top_attributions': [{
                'feature': flat_feature_names[f_i],
                'value': float(X_te_flat[tp_i, f_i]),
                'shap_value': float(pos_shap[tp_i, f_i])
            } for f_i in top_feats]
        }
        
    if len(fp_indices) > 0:
        fp_i = int(fp_indices[0])
        top_feats = np.argsort(pos_shap[fp_i])[::-1][:5]
        examples['false_positive_example'] = {
            'test_idx': fp_i,
            'prob': float(test_probs[fp_i]),
            'top_attributions': [{
                'feature': flat_feature_names[f_i],
                'value': float(X_te_flat[fp_i, f_i]),
                'shap_value': float(pos_shap[fp_i, f_i])
            } for f_i in top_feats]
        }
        
    out = {
        'method': 'TreeSHAP (Random Forest on Train-fold-fitted 60-dim features)',
        'background_set': 'Training fold 0 only (no leakage)',
        'global_channel_importance': channel_importance,
        'temporal_bin_importance': bin_importance,
        'worked_cases': examples,
        'limitations_note': 'TreeSHAP treats flattened 10x6 telemetry as independent dimensions, omitting recurrent sequential dependencies. DistanceDelta_m is the per-bin distance gap against the causal reference lap, not a cumulative sum.'
    }
    
    with open(os.path.join(PROJECT_ROOT, 'experiments', 'shap_explanations.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print("SHAP explanations computed and saved to experiments/shap_explanations.json")
    print("Channel importance:", channel_importance)
    print("Temporal bin importance:", bin_importance)

if __name__ == '__main__':
    compute_shap_explanations()
