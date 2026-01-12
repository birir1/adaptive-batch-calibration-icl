import torch
import torch.nn as nn
import torch.optim as optim


class DirichletCalibrator(nn.Module):
    """
    Dirichlet calibration model:
        log(p_cal) = W log(p) + b
    """

    def __init__(self, num_classes: int):
        super().__init__()
        self.linear = nn.Linear(num_classes, num_classes)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Input: logits
        Output: calibrated logits
        """
        log_probs = torch.log_softmax(logits, dim=1)
        calibrated_log_probs = self.linear(log_probs)
        return calibrated_log_probs


def fit_dirichlet_calibration(
    logits: torch.Tensor,
    labels: torch.Tensor,
    lr: float = 0.01,
    max_iter: int = 1000,
    device: str = "cpu",
):
    """
    Fit Dirichlet calibration model.
    """

    num_classes = logits.size(1)
    model = DirichletCalibrator(num_classes).to(device)

    logits = logits.to(device)
    labels = labels.to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.NLLLoss()

    model.train()
    for _ in range(max_iter):
        optimizer.zero_grad()
        loss = criterion(model(logits), labels)
        loss.backward()
        optimizer.step()

    return model


@torch.no_grad()
def apply_dirichlet_calibration(
    model: DirichletCalibrator,
    logits: torch.Tensor,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Apply trained Dirichlet calibration.
    Returns calibrated logits.
    """

    model.eval()
    logits = logits.to(device)
    return model(logits).cpu()
