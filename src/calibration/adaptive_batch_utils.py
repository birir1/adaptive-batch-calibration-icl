import torch
import torch.nn.functional as F


def batch_entropy(logits):
    """
    Compute mean predictive entropy of a batch.

    Args:
        logits: Tensor [B, C]

    Returns:
        entropy: scalar Tensor
    """
    probs = F.softmax(logits, dim=1)
    entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=1)
    return entropy.mean()


def batch_statistics(entropy, eps=1e-6):
    """
    Map batch entropy to an adaptive temperature.

    Args:
        entropy: scalar Tensor
        eps: numerical stability

    Returns:
        temperature: scalar Tensor
    """

    # Normalize entropy into temperature space
    temperature = 1.0 + entropy

    return torch.clamp(temperature, min=1.0 + eps, max=10.0)
