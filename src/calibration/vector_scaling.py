import torch
import torch.nn as nn
import torch.optim as optim


class VectorScaling(nn.Module):
    """
    Vector Scaling calibration:
        z_cal = w * z + b
    where w and b are learned per-class parameters.
    """

    def __init__(self, num_classes: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_classes))
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits * self.weight + self.bias


def fit_vector_scaling(
    logits: torch.Tensor,
    labels: torch.Tensor,
    lr: float = 0.01,
    max_iter: int = 1000,
    device: str = "cpu",
):
    """
    Fits vector scaling parameters on validation logits.
    """

    num_classes = logits.size(1)
    model = VectorScaling(num_classes).to(device)

    logits = logits.to(device)
    labels = labels.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(max_iter):
        optimizer.zero_grad()
        loss = criterion(model(logits), labels)
        loss.backward()
        optimizer.step()

    return model


@torch.no_grad()
def apply_vector_scaling(
    model: VectorScaling,
    logits: torch.Tensor,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Applies trained vector scaling model to logits.
    """

    model.eval()
    logits = logits.to(device)
    return model(logits).cpu()
