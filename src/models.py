import torch
import torch.nn as nn
import numpy as np

class VanillaRNN(nn.Module):
    def __init__(self, in_channels=6, hidden_dim=32, activation="relu", g=1.0):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.activation_name = activation.lower()
        self.g = g
        
        self.U = nn.Linear(in_channels, hidden_dim)
        # Recurrent weight W = g * Q with orthogonal Q
        q, _ = torch.linalg.qr(torch.randn(hidden_dim, hidden_dim))
        self.W = nn.Parameter(g * q)
        self.b = nn.Parameter(torch.zeros(hidden_dim))
        self.fc = nn.Linear(hidden_dim, 2)
        
    def act(self, z):
        if self.activation_name == "relu":
            return torch.relu(z)
        elif self.activation_name == "tanh":
            return torch.tanh(z)
        elif self.activation_name == "gelu":
            return torch.nn.functional.gelu(z)
        elif self.activation_name == "swish":
            return torch.nn.functional.silu(z)
        raise ValueError(f"Unknown activation: {self.activation_name}")
        
    def act_derivative(self, z):
        if self.activation_name == "relu":
            return (z > 0).float()
        elif self.activation_name == "tanh":
            return 1.0 - torch.tanh(z)**2
        elif self.activation_name == "swish":
            sig = torch.sigmoid(z)
            return sig * (1.0 + z * (1.0 - sig))
        elif self.activation_name == "gelu":
            phi = (1.0 / np.sqrt(2.0 * np.pi)) * torch.exp(-0.5 * z**2)
            Phi = 0.5 * (1.0 + torch.erf(z / np.sqrt(2.0)))
            return Phi + z * phi
        raise ValueError(f"Unknown activation: {self.activation_name}")
            
    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        h = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        for t in range(seq_len):
            a_t = torch.matmul(h, self.W.t()) + self.U(x[:, t, :]) + self.b
            h = self.act(a_t)
        return self.fc(h)

class GRUModel(nn.Module):
    def __init__(self, in_channels=6, hidden_dim=32):
        super().__init__()
        self.gru = nn.GRU(in_channels, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 2)
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

class LSTMModel(nn.Module):
    def __init__(self, in_channels=6, hidden_dim=32):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 2)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

class CNN1DModel(nn.Module):
    def __init__(self, in_channels=6, activation="relu"):
        super().__init__()
        act_map = {
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "gelu": nn.GELU(),
            "swish": nn.SiLU(),
        }
        act = act_map[activation.lower()]
        self.conv1 = nn.Conv1d(in_channels, 16, kernel_size=3, padding=1)
        self.act1 = act
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.act2 = act
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.act3 = act
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, 2)
    def forward(self, x):
        x_p = x.permute(0, 2, 1)
        x1 = self.act1(self.conv1(x_p))
        x2 = self.act2(self.conv2(x1))
        x3 = self.act3(self.conv3(x2))
        pooled = self.gap(x3).squeeze(-1)
        return self.fc(pooled)
