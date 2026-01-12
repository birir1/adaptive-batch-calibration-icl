import numpy as np
import torch

from src.evaluation.metrics import (
    expected_calibration_error,
    adaptive_ece,
    negative_log_likelihood,
    brier_score,
)

# IMPORTANT: import from plots, NOT metrics
from src.evaluation.plots import reliability_diagram


def main():
    """
    Simple sanity-check script for calibration metrics and plots.
    """

    # ------------------------------------------------------------------
    # Dummy test data (binary classification)
    # Shape: [N, 2] for probs, [N] for labels
    # ------------------------------------------------------------------
    probs = torch.tensor(
        [
            [0.9, 0.1],
            [0.6, 0.4],
            [0.4, 0.6],
            [0.2, 0.8],
        ],
        dtype=torch.float32,
    )

    labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    ece = expected_calibration_error(probs, labels, n_bins=10)
    aece = adaptive_ece(probs, labels)
    nll = negative_log_likelihood(probs, labels)
    brier = brier_score(probs, labels)

    print("ECE:", ece)
    print("Adaptive ECE:", aece)
    print("NLL:", nll)
    print("Brier:", brier)

    # ------------------------------------------------------------------
    # Reliability diagram
    # ------------------------------------------------------------------
    reliability_diagram(
        probs,
        labels,
        n_bins=10,
        title="Test Reliability Diagram",
        save_path=None,  # set path if you want to save instead of show
    )


if __name__ == "__main__":
    main()
