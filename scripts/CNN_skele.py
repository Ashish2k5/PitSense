import torch
import torch.nn as nn

class ActivationCNN(nn.Module):
    """
    3-layer 1D-CNN feature extractor for pit-stop telemetry windows.
    Architecture deliberately small (16->32->64 filters) to keep the
    Jacobian-based Lyapunov stability derivation tractable per layer.
    """
    def __init__(self, in_channels=6, activation='relu', num_classes=2):
        super().__init__()

        act_map = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'gelu': nn.GELU(),
            'swish': nn.SiLU(),  # SiLU == Swish
        }
        if activation not in act_map:
            raise ValueError(f"activation must be one of {list(act_map.keys())}")
        self.activation_name = activation

        self.conv1 = nn.Conv1d(in_channels, 16, kernel_size=3, padding=1)
        self.act1  = act_map[activation]

        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.act2  = act_map[activation]

        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.act3  = act_map[activation]

        self.gap = nn.AdaptiveAvgPool1d(1)      # global average pooling
        self.fc  = nn.Linear(64, num_classes)   # placeholder head; RF/XGBoost
                                                  # will consume the 64-dim
                                                  # feature vector instead
                                                  # of this fc layer later

    def forward(self, x, return_features=False):
        # x shape MUST be (batch, channels, sequence_length) = (batch, 6, n_bins)
        # If x comes straight from the pipeline as (batch, n_bins, 6),
        # permute BEFORE calling this: x = x.permute(0, 2, 1)
        x1 = self.act1(self.conv1(x))
        x2 = self.act2(self.conv2(x1))
        x3 = self.act3(self.conv3(x2))

        pooled = self.gap(x3).squeeze(-1)  # (batch, 64) -- feature vector for RF/XGBoost

        if return_features:
            return pooled

        return self.fc(pooled)


if __name__ == "__main__":
    # sanity check at the ACTUAL scale this model will see:
    # ~9-10 bins (90-100s lap / 10s bins), 6 channels, not the old fictional 200/1
    BATCH_SIZE = 8
    N_CHANNELS = 6
    N_BINS = 10  # match your real bin count from the pipeline output

    dummy_input = torch.randn(BATCH_SIZE, N_CHANNELS, N_BINS)

    for act in ['relu', 'tanh', 'gelu', 'swish']:
        model = ActivationCNN(activation=act)
        out = model(dummy_input)
        feats = model(dummy_input, return_features=True)
        print(f"{act:6s} | output shape: {tuple(out.shape)} | feature shape: {tuple(feats.shape)}")

    # Reminder: real pipeline output X has shape (num_laps, n_bins, 6).
    # Before feeding it into this model:
    #   X_tensor = torch.tensor(X, dtype=torch.float32).permute(0, 2, 1)
    #   -> (num_laps, 6, n_bins)