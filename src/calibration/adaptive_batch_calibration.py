import torch
import torch.nn.functional as F


# ============================================================
# Entropy Utilities
# ============================================================

def batch_entropy(probs: torch.Tensor) -> torch.Tensor:
    """
    Computes per-instance entropy.

    Args:
        probs: Tensor of shape [B, C] (probabilities)

    Returns:
        Tensor of shape [B] (entropy per instance)
    """
    return -torch.sum(probs * torch.log(probs + 1e-12), dim=1)


def batch_statistics(probs: torch.Tensor) -> dict:
    """
    Computes batch-level uncertainty statistics.

    Args:
        probs: Tensor of shape [B, C]

    Returns:
        Dictionary of batch statistics
    """
    entropies = batch_entropy(probs)

    return {
        "mean_entropy": entropies.mean(),
        "entropy_std": entropies.std(unbiased=False),
        "max_confidence_mean": probs.max(dim=1).values.mean(),
    }


# ============================================================
# Adaptive Temperature Function
# ============================================================

def adaptive_temperature(
    instance_entropy: torch.Tensor,
    batch_entropy_std: torch.Tensor,
    base_temperature: float,
    alpha: float,
    beta: float
) -> torch.Tensor:
    """
    Computes per-instance adaptive temperature.

    Args:
        instance_entropy: Tensor [B]
        batch_entropy_std: Scalar tensor
        base_temperature: Base temperature scalar
        alpha: Instance sensitivity coefficient
        beta: Batch sensitivity coefficient

    Returns:
        Tensor [B] of temperatures
    """
    temperature = (
        base_temperature
        * (1.0 + alpha * instance_entropy)
        * (1.0 + beta * batch_entropy_std)
    )

    # Numerical stability
    temperature = torch.clamp(temperature, min=0.05, max=10.0)

    return temperature


# ============================================================
# Adaptive Batch Calibrator
# ============================================================

class AdaptiveBatchCalibrator:
    """
    Adaptive Batch Calibration (ABC) for post-hoc probability calibration.

    - Instance-aware (entropy-based)
    - Batch-aware (entropy dispersion)
    - Model-agnostic
    """

    def __init__(
        self,
        base_temperature: float = 1.0,
        alpha: float = 1.0,
        beta: float = 1.0
    ):
        self.base_temperature = base_temperature
        self.alpha = alpha
        self.beta = beta

        # Optional: for logging / analysis
        self.last_stats = None

    @torch.no_grad()
    def calibrate(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Calibrates logits using adaptive batch temperature scaling.

        Args:
            logits: Tensor of shape [B, C]

        Returns:
            Calibrated probabilities: Tensor [B, C]
        """
        # Convert logits to probabilities
        probs = F.softmax(logits, dim=-1)

        # Compute batch statistics
        stats = batch_statistics(probs)
        entropies = batch_entropy(probs)

        # Compute adaptive temperature per instance
        temperatures = adaptive_temperature(
            instance_entropy=entropies,
            batch_entropy_std=stats["entropy_std"],
            base_temperature=self.base_temperature,
            alpha=self.alpha,
            beta=self.beta
        ).unsqueeze(1)  # [B, 1]

        # Apply temperature scaling
        scaled_logits = logits / temperatures
        calibrated_probs = F.softmax(scaled_logits, dim=-1)

        # Store stats for analysis/debugging
        self.last_stats = {
            "mean_entropy": stats["mean_entropy"].item(),
            "entropy_std": stats["entropy_std"].item(),
            "mean_temperature": temperatures.mean().item(),
            "max_temperature": temperatures.max().item(),
            "min_temperature": temperatures.min().item(),
        }

        return calibrated_probs
