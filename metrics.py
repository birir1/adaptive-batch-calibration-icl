import torch
import torch.nn.functional as F


# ============================================================
# Core Metrics
# ============================================================

def negative_log_likelihood(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """
    NLL = -log p(y|x)

    Args:
        probs: [N, C]
        labels: [N]

    Returns:
        Scalar NLL
    """
    log_probs = torch.log(probs + 1e-12)
    return F.nll_loss(log_probs, labels).item()


def brier_score(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Brier score for multi-class classification.
    """
    num_classes = probs.size(1)
    one_hot = F.one_hot(labels, num_classes=num_classes).float()
    return torch.mean(torch.sum((probs - one_hot) ** 2, dim=1)).item()


def accuracy(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Classification accuracy.
    """
    preds = probs.argmax(dim=1)
    return (preds == labels).float().mean().item()


# ============================================================
# Expected Calibration Error (ECE)
# ============================================================

def expected_calibration_error(
    probs: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 15
) -> float:
    """
    Computes Expected Calibration Error (ECE).

    Args:
        probs: [N, C]
        labels: [N]
        n_bins: Number of confidence bins

    Returns:
        Scalar ECE
    """
    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(labels)

    ece = torch.zeros(1, device=probs.device)

    bin_boundaries = torch.linspace(0, 1, n_bins + 1)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)

        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return ece.item()


# ============================================================
# Unified Interface
# ============================================================

def compute_all_metrics(
    probs: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 15
) -> dict:
    """
    Computes all evaluation metrics used in ABC-ICL.
    """
    return {
        "accuracy": accuracy(probs, labels),
        "nll": negative_log_likelihood(probs, labels),
        "brier": brier_score(probs, labels),
        "ece": expected_calibration_error(probs, labels, n_bins),
    }
