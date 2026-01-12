import torch
import torch.nn as nn
import torch.optim as optim


class MLPCalibrator(nn.Module):
    """
    Nonlinear MLP-based calibration model.
    """

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(num_classes, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return self.net(logits)


def fit_mlp_calibration(
    logits: torch.Tensor,
    labels: torch.Tensor,
    lr: float = 1e-3,
    max_iter: int = 500,
    device: str = "cpu",
):
    """
    Train MLP calibration model.
    """

    num_classes = logits.size(1)
    model = MLPCalibrator(num_classes).to(device)

    logits = logits.to(device)
    labels = labels.to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(max_iter):
        optimizer.zero_grad()
        loss = criterion(model(logits), labels)
        loss.backward()
        optimizer.step()

    return model


@torch.no_grad()
def apply_mlp_calibration(
    model: MLPCalibrator,
    logits: torch.Tensor,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Apply trained MLP calibration.
    """

    model.eval()
    logits = logits.to(device)
    return model(logits).cpu()
