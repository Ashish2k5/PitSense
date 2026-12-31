import sys, os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)
import torch
import numpy as np
import json
from sklearn.preprocessing import StandardScaler
from src.models import VanillaRNN

def compute_initialization_stability(X, activations=['relu', 'tanh', 'swish', 'gelu'], g_values=[0.8, 1.0, 1.2], hidden_dim=32, n_samples=200):
    # Standardize inputs to match trained models and eliminate raw magnitude artifacts
    scaler = StandardScaler()
    N, T, C = X.shape
    X_scaled = scaler.fit_transform(X.reshape(-1, C)).reshape(N, T, C)

    np.random.seed(42)
    torch.manual_seed(42)
    idx = np.random.choice(len(X_scaled), size=min(n_samples, len(X_scaled)), replace=False)
    X_sub = torch.tensor(X_scaled[idx], dtype=torch.float32)

    results = {}
    for g in g_values:
        # Shared Q and U across all activations for fair controlled comparison
        q, _ = torch.linalg.qr(torch.randn(hidden_dim, hidden_dim))
        shared_W = g * q
        shared_U = torch.nn.Linear(6, hidden_dim)
        shared_b = torch.zeros(hidden_dim)

        for act in activations:
            if act not in results: results[act] = {}
            model = VanillaRNN(in_channels=6, hidden_dim=hidden_dim, activation=act, g=g)
            model.W = torch.nn.Parameter(shared_W.clone())
            model.U.weight = torch.nn.Parameter(shared_U.weight.clone())
            model.U.bias = torch.nn.Parameter(shared_U.bias.clone())
            model.b = torch.nn.Parameter(shared_b.clone())

            lyapunov_list = []
            grad_ratio_list = []
            active_list = []

            with torch.no_grad():
                for i in range(len(X_sub)):
                    x_seq = X_sub[i:i+1]
                    h = torch.zeros(1, hidden_dim)
                    J_chain = torch.eye(hidden_dim)
                    h_1_grad_chain = torch.eye(hidden_dim)

                    for t in range(10):
                        a_t = torch.matmul(h, model.W.t()) + model.U(x_seq[:, t, :]) + model.b
                        h = model.act(a_t)
                        f_prime = model.act_derivative(a_t).squeeze(0)
                        if act == 'relu':
                            active_list.append((f_prime > 0).float().mean().item())
                        J_t = torch.diag(f_prime) @ model.W
                        J_chain = J_t @ J_chain
                        if t >= 1:
                            h_1_grad_chain = J_t @ h_1_grad_chain

                    s_vals = torch.linalg.svdvals(J_chain)
                    spectral_norm = s_vals[0].item()
                    lambda_T = (1.0 / 10.0) * np.log(max(spectral_norm, 1e-12))
                    lyapunov_list.append(lambda_T)
                    grad_ratio = torch.norm(h_1_grad_chain, p='fro').item() / np.sqrt(hidden_dim)
                    grad_ratio_list.append(grad_ratio)

            gamma_val = {'relu': 1.0, 'tanh': 1.0, 'swish': 1.09984, 'gelu': 1.12890}[act]
            results[act][f'g_{g}'] = {
                'empirical_mean_lambda_T': float(np.mean(lyapunov_list)),
                'empirical_std_lambda_T': float(np.std(lyapunov_list)),
                'empirical_mean_grad_ratio': float(np.mean(grad_ratio_list)),
                'empirical_std_grad_ratio': float(np.std(grad_ratio_list)),
                'theoretical_gamma': gamma_val,
                'theoretical_bound_T10': float((gamma_val * g)**10),
                'active_units_fraction': float(np.mean(active_list)) if act == 'relu' else 1.0
            }

    out_path = os.path.join(PROJECT_ROOT, 'experiments', 'empirical_stability_measurements.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Standardized stability measurements saved to {out_path}")
    return results

if __name__ == '__main__':
    data_path = os.path.join(PROJECT_ROOT, 'data', 'pitsense_ALLDRIVERS_Bahrain_2024.npz')
    data = np.load(data_path)
    compute_initialization_stability(data['X'])
