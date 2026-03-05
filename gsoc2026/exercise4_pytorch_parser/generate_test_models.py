"""
generate_test_models.py
=======================
Creates and saves small PyTorch models (.pt files) containing each of the
six target layer types so that the parser can be validated end-to-end.

Run:
    python generate_test_models.py

Output files:
    models/model_elu.pt
    models/model_maxpool2d.pt
    models/model_batchnorm2d.pt
    models/model_rnn.pt
    models/model_lstm.pt
    models/model_gru.pt
    models/model_combined.pt
"""

import torch
import torch.nn as nn
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(OUT_DIR, exist_ok=True)


def save(model: nn.Module, name: str) -> str:
    """Script and save a model, return its path."""
    path = os.path.join(OUT_DIR, name)
    scripted = torch.jit.script(model)
    torch.jit.save(scripted, path)
    print(f"  Saved: {path}")
    return path


# ELU
class ELUModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(16, 16)
        self.elu    = nn.ELU(alpha=1.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.elu(self.linear(x))


# MaxPool2D
class MaxPool2DModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv   = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.pool   = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(torch.relu(self.conv(x)))


# BatchNorm2D
class BatchNorm2DModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.bn   = nn.BatchNorm2d(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.bn(self.conv(x)))


# RNN
class RNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn    = nn.RNN(input_size=10, hidden_size=20,
                             num_layers=2, batch_first=True,
                             nonlinearity='tanh')
        self.linear = nn.Linear(20, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.linear(out[:, -1, :])


# LSTM
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=10, hidden_size=32,
                              num_layers=2, batch_first=True,
                              bidirectional=False)
        self.linear = nn.Linear(32, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.linear(out[:, -1, :])


# GRU
class GRUModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru    = nn.GRU(input_size=10, hidden_size=32,
                             num_layers=2, batch_first=True,
                             bidirectional=False)
        self.linear = nn.Linear(32, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.linear(out[:, -1, :])


# Combined model
# NOTE: A single nn.Module combining all six layer types cannot be trivially
# scripted because the data flows are incompatible (image vs. sequence).
# We instead save a Sequential that exercises ELU + MaxPool2D + BN together,
# and keep RNN/LSTM/GRU as separate models.

class CNNBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.bn   = nn.BatchNorm2d(8)
        self.elu  = nn.ELU(alpha=1.0)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flat = nn.Flatten()
        self.fc   = nn.Linear(8 * 14 * 14, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.elu(self.bn(self.conv(x))))
        return self.fc(self.flat(x))


if __name__ == "__main__":
    print("Generating test models …")
    torch.manual_seed(42)

    save(ELUModel().eval(),        "model_elu.pt")
    save(MaxPool2DModel().eval(),  "model_maxpool2d.pt")
    save(BatchNorm2DModel().eval(),"model_batchnorm2d.pt")
    save(RNNModel().eval(),        "model_rnn.pt")
    save(LSTMModel().eval(),       "model_lstm.pt")
    save(GRUModel().eval(),        "model_gru.pt")
    save(CNNBlock().eval(),        "model_combined.pt")

    print("\nAll models saved successfully.")