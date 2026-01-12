import torch
import torch.nn.functional as F


# -------------------------------
# 0. No Calibration (Reference)
# -------------------------------
def no_calibration(logits: torch.Tensor) -> torch.Tensor:
    """
    logits: [num_classes]
    """
    return F.softmax(logits, dim=-1)


# -------------------------------
# 1. Temperature Scaling (TS)
# -------------------------------
def temperature_scaling(
    logits: torch.Tensor,
    temperature: float
) -> torch.Tensor:
    """
    logits: [num_classes]
    temperature: scalar > 0
    """
    scaled_logits = logits / temperature
    return F.softmax(scaled_logits, dim=-1)


# -----------------------------------
# 2. Batch Temperature Scaling (BTS)
# -----------------------------------
def batch_temperature_scaling(
    batch_logits: torch.Tensor,
    temperature: float
) -> torch.Tensor:
    """
    batch_logits: [batch_size, num_classes]
    """
    scaled_logits = batch_logits / temperature
    return F.softmax(scaled_logits, dim=-1)


# -----------------------------------------
# 3. Entropy-Conditioned Scaling (ECS)
# -----------------------------------------
def entropy_conditioned_scaling(
    logits: torch.Tensor,
    base_temperature: float,
    entropy: float,
    alpha: float = 1.0
) -> torch.Tensor:
    """
    logits: [num_classes]
    entropy: scalar uncertainty
    alpha: controls sensitivity to entropy
    """
    adaptive_temperature = base_temperature * (1.0 + alpha * entropy)
    scaled_logits = logits / adaptive_temperature
    return F.softmax(scaled_logits, dim=-1)
