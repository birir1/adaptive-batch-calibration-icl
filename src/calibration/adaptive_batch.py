import torch
from src.calibration.adaptive_batch_utils import batch_entropy, batch_statistics


def adaptive_batch_calibration(
    logits,
    labels,
    batch_size,
    device=None
):
    if device is None:
        device = logits.device

    logits = logits.to(device)
    labels = labels.to(device)

    calibrated_logits = logits.clone()
    N = logits.size(0)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)

        batch_logits = logits[start:end]

        entropy = batch_entropy(batch_logits)
        temperature = batch_statistics(entropy)

        calibrated_logits[start:end] = batch_logits / temperature

    return calibrated_logits
