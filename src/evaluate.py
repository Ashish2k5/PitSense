import sys, os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)
import json
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, precision_recall_curve, auc, precision_score, recall_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from src.models import VanillaRNN, GRUModel, LSTMModel, CNN1DModel
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Set seed function
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def evaluate_predictions(y_true, y_probs, threshold=0.5):
    y_pred = (y_probs >= threshold).astype(int)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_pos = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_neg = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_probs)
    pr_auc = auc(recall_curve, precision_curve)
    
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()
    
    return {
        'macro_f1': float(macro_f1),
        'f1_pos': float(f1_pos),
        'f1_neg': float(f1_neg),
        'pr_auc': float(pr_auc),
        'precision': float(prec),
        'recall': float(rec),
        'confusion_matrix': cm
    }

def run_benchmark():
    data = np.load(os.path.join(PROJECT_ROOT, 'data', 'pitsense_ALLDRIVERS_Bahrain_2024.npz'))
    X_raw = data['X'] # (1127, 10, 6)
    y_raw = np.load(os.path.join(PROJECT_ROOT, 'data', 'y_v2_pure_next_lap.npy')) # (1127,)
    
    with open(os.path.join(PROJECT_ROOT, 'experiments', 'split_manifest_5fold.json'), 'r') as f:
        split_manifest = json.load(f)
        
    SEEDS = [42, 101, 2024, 7, 999]
    IMBALANCE_METHODS = ['class_weight', 'smote']
    
    # Model families to evaluate
    MODEL_FAMILIES = [
        ('rnn_relu', 'rnn', 'relu'),
        ('rnn_tanh', 'rnn', 'tanh'),
        ('rnn_swish', 'rnn', 'swish'),
        ('rnn_gelu', 'rnn', 'gelu'),
        ('gru', 'gru', None),
        ('lstm', 'lstm', None),
        ('cnn_relu', 'cnn', 'relu'),
        ('rf', 'rf', None),
        ('xgb', 'xgb', None)
    ]
    
    all_results = {}
    
    # Natural prevalence baseline
    pos_prevalence = float(y_raw.sum() / len(y_raw))
    print(f"Dataset total: {len(y_raw)}, Positives: {y_raw.sum()} ({pos_prevalence*100:.2f}%)")
    
    for model_key, arch, act in MODEL_FAMILIES:
        all_results[model_key] = {}
        print(f"\n==================== Benchmarking {model_key.upper()} ====================")
        
        for imb in IMBALANCE_METHODS:
            print(f"--- Imbalance strategy: {imb} ---")
            seed_metrics = []
            
            for seed in SEEDS:
                set_seed(seed)
                fold_metrics = []
                
                for fold_name, fold_info in split_manifest.items():
                    tr_idx = np.array(fold_info['train_indices'])
                    te_idx = np.array(fold_info['test_indices'])
                    
                    X_tr_raw = X_raw[tr_idx] # (N_tr, 10, 6)
                    y_tr = y_raw[tr_idx]
                    X_te_raw = X_raw[te_idx] # (N_te, 10, 6)
                    y_te = y_raw[te_idx]
                    
                    # Fit scaler on training fold only
                    scaler = StandardScaler()
                    N_tr, T, C = X_tr_raw.shape
                    N_te, _, _ = X_te_raw.shape
                    
                    X_tr_scaled = scaler.fit_transform(X_tr_raw.reshape(-1, C)).reshape(N_tr, T, C)
                    X_te_scaled = scaler.transform(X_te_raw.reshape(-1, C)).reshape(N_te, T, C)
                    
                    # Prepare SMOTE or class-weight
                    if imb == 'smote':
                        # Flatten 10x6 to 60-dim for SMOTE
                        smote = SMOTE(random_state=seed, k_neighbors=min(5, int(y_tr.sum()) - 1))
                        X_tr_flat = X_tr_scaled.reshape(N_tr, -1)
                        X_tr_res_flat, y_tr_res = smote.fit_resample(X_tr_flat, y_tr)
                        X_tr_final = X_tr_res_flat.reshape(-1, T, C)
                        y_tr_final = y_tr_res
                        class_weights = None
                    else:
                        X_tr_final = X_tr_scaled
                        y_tr_final = y_tr
                        n_neg = (y_tr == 0).sum()
                        n_pos = (y_tr == 1).sum()
                        weight_pos = n_neg / max(n_pos, 1)
                        class_weights = torch.tensor([1.0, float(weight_pos)], dtype=torch.float32)
                        
                    # Model training
                    if arch in ['rnn', 'gru', 'lstm', 'cnn']:
                        if arch == 'rnn':
                            model = VanillaRNN(in_channels=6, hidden_dim=32, activation=act, g=1.0)
                        elif arch == 'gru':
                            model = GRUModel(in_channels=6, hidden_dim=32)
                        elif arch == 'lstm':
                            model = LSTMModel(in_channels=6, hidden_dim=32)
                        elif arch == 'cnn':
                            model = CNN1DModel(in_channels=6, activation=act)
                            
                        if imb == 'class_weight' and class_weights is not None:
                            criterion = nn.CrossEntropyLoss(weight=class_weights)
                        else:
                            criterion = nn.CrossEntropyLoss()
                            
                        optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
                        
                        X_tr_t = torch.tensor(X_tr_final, dtype=torch.float32)
                        y_tr_t = torch.tensor(y_tr_final, dtype=torch.long)
                        X_te_t = torch.tensor(X_te_scaled, dtype=torch.float32)
                        
                        model.train()
                        # Train for 25 epochs
                        batch_size = 64
                        n_batches = int(np.ceil(len(X_tr_t) / batch_size))
                        for epoch in range(25):
                            perm = torch.randperm(len(X_tr_t))
                            for b in range(n_batches):
                                b_idx = perm[b*batch_size : (b+1)*batch_size]
                                optimizer.zero_grad()
                                out = model(X_tr_t[b_idx])
                                loss = criterion(out, y_tr_t[b_idx])
                                loss.backward()
                                optimizer.step()
                                
                        model.eval()
                        with torch.no_grad():
                            logits = model(X_te_t)
                            probs = torch.softmax(logits, dim=1)[:, 1].numpy()
                            
                    elif arch == 'rf':
                        # Tree models consume flattened features (60 features)
                        X_tr_feat = X_tr_final.reshape(len(X_tr_final), -1)
                        X_te_feat = X_te_scaled.reshape(len(X_te_scaled), -1)
                        
                        cw = 'balanced' if imb == 'class_weight' else None
                        rf = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight=cw, random_state=seed, n_jobs=-1)
                        rf.fit(X_tr_feat, y_tr_final)
                        probs = rf.predict_proba(X_te_feat)[:, 1]
                        
                    elif arch == 'xgb':
                        X_tr_feat = X_tr_final.reshape(len(X_tr_final), -1)
                        X_te_feat = X_te_scaled.reshape(len(X_te_scaled), -1)
                        
                        spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1) if imb == 'class_weight' else 1.0
                        xgb = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, scale_pos_weight=spw, random_state=seed, eval_metric='logloss')
                        xgb.fit(X_tr_feat, y_tr_final)
                        probs = xgb.predict_proba(X_te_feat)[:, 1]
                        
                    # Evaluate fold
                    eval_res = evaluate_predictions(y_te, probs, threshold=0.5)
                    fold_metrics.append(eval_res)
                    
                # Aggregate across 5 folds for this seed
                seed_macro_f1 = np.mean([fm['macro_f1'] for fm in fold_metrics])
                seed_f1_pos = np.mean([fm['f1_pos'] for fm in fold_metrics])
                seed_pr_auc = np.mean([fm['pr_auc'] for fm in fold_metrics])
                seed_prec = np.mean([fm['precision'] for fm in fold_metrics])
                seed_rec = np.mean([fm['recall'] for fm in fold_metrics])
                
                seed_metrics.append({
                    'seed': seed,
                    'macro_f1': float(seed_macro_f1),
                    'f1_pos': float(seed_f1_pos),
                    'pr_auc': float(seed_pr_auc),
                    'precision': float(seed_prec),
                    'recall': float(seed_rec)
                })
                
            all_results[model_key][imb] = {
                'macro_f1_mean': float(np.mean([sm['macro_f1'] for sm in seed_metrics])),
                'macro_f1_std': float(np.std([sm['macro_f1'] for sm in seed_metrics])),
                'f1_pos_mean': float(np.mean([sm['f1_pos'] for sm in seed_metrics])),
                'f1_pos_std': float(np.std([sm['f1_pos'] for sm in seed_metrics])),
                'pr_auc_mean': float(np.mean([sm['pr_auc'] for sm in seed_metrics])),
                'pr_auc_std': float(np.std([sm['pr_auc'] for sm in seed_metrics])),
                'precision_mean': float(np.mean([sm['precision'] for sm in seed_metrics])),
                'recall_mean': float(np.mean([sm['recall'] for sm in seed_metrics])),
                'per_seed_runs': seed_metrics
            }
            res_summary = all_results[model_key][imb]
            print(f"--> Macro-F1: {res_summary['macro_f1_mean']:.4f} +/- {res_summary['macro_f1_std']:.4f} | "
                  f"F1-Pos: {res_summary['f1_pos_mean']:.4f} +/- {res_summary['f1_pos_std']:.4f} | "
                  f"PR-AUC: {res_summary['pr_auc_mean']:.4f} +/- {res_summary['pr_auc_std']:.4f}")
                  
    # Add constant baseline
    all_results['baseline_constant_no_pit'] = {
        'macro_f1': float(f1_score(y_raw, np.zeros_like(y_raw), average='macro', zero_division=0)),
        'f1_pos': 0.0,
        'f1_neg': float(f1_score(y_raw, np.zeros_like(y_raw), pos_label=0, zero_division=0)),
        'pr_auc': float(pos_prevalence),
        'note': 'Constant no-pit prediction baseline across 1127 windows'
    }
    
    with open(os.path.join(PROJECT_ROOT, 'experiments', 'benchmark_results_5seed.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    print("\nBenchmark completed. Results saved to experiments/benchmark_results_5seed.json")
    return all_results

if __name__ == '__main__':
    run_benchmark()
