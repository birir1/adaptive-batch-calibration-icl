import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class NeuralTemperatureScaler(nn.Module):
    """
    Neural network that predicts a temperature per sample
    based on model logits.
    """

    def __init__(self, num_classes, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_classes, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, logits):
        # Ensure positive temperature
        temperature = F.softplus(self.net(logits)) + 1e-6
        return temperature


def train_neural_temperature_scaler(
    logits,
    labels,
    lr=1e-3,
    epochs=50,
    weight_decay=1e-4,
    device="cpu",
):
    """
    Train neural temperature scaling model.
    """
    logits = logits.to(device)
    labels = labels.to(device)

    num_classes = logits.size(1)
    model = NeuralTemperatureScaler(num_classes).to(device)

    optimizer = optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()

        temperatures = model(logits)
        scaled_logits = logits / temperatures

        loss = F.cross_entropy(scaled_logits, labels)
        loss.backward()
        optimizer.step()

    return model


@torch.no_grad()
def apply_neural_temperature_scaling(logits, model, device="cpu"):
    """
    Apply trained neural temperature scaler.
    """
    logits = logits.to(device)
    model = model.to(device)
    model.eval()

    temperatures = model(logits)
    scaled_logits = logits / temperatures
    return scaled_logits
