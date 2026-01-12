# run_calibration.py
import torch
from src.calibration.adaptive_batch_calibration import AdaptiveBatchCalibrator

from metrics import compute_all_metrics

# --------------------------------------------------
# Load saved logits (produced by baseline inference)
# --------------------------------------------------
logits = torch.load("outputs/ag_news_logits.pt")     # [N, C]
labels = torch.load("outputs/ag_news_labels.pt")     # [N]

device = "cuda" if torch.cuda.is_available() else "cpu"
logits = logits.to(device)
labels = labels.to(device)

# --------------------------------------------------
# Initialize calibrator
# --------------------------------------------------
calibrator = AdaptiveBatchCalibrator(
    base_temperature=1.0,
    alpha=1.2,
    beta=0.8
)

# --------------------------------------------------
# Calibrate
# --------------------------------------------------
calibrated_probs = calibrator.calibrate(logits)

# --------------------------------------------------
# Evaluate
# --------------------------------------------------
metrics = compute_all_metrics(
    probs=calibrated_probs,
    labels=labels,
    n_bins=15
)

print("Calibration stats:", calibrator.last_stats)
print("Evaluation metrics:", metrics)
