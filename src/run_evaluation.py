import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.utils.logging import get_logger
from src.evaluation.metrics import accuracy, nll, ece
from src.utils.save_tables import save_metrics_table

from src.calibration.temperature_scaling import (
    learn_temperature,
    apply_temperature,
)
from src.calibration.adaptive_batch import adaptive_batch_calibration
from src.calibration.neural_scaling import (
    train_neural_temperature_scaler,
    apply_neural_temperature_scaling,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--output_file", type=str, required=True)
    args = parser.parse_args()

    logger = get_logger(__name__)

    logits_dir = Path(args.logits_dir)
    logits = torch.load(logits_dir / "logits.pt")
    labels = torch.load(logits_dir / "labels.pt")

    device = logits.device
    labels = labels.to(device)

    logger.info(f"Loaded logits: {logits.shape}")

    results = {}

    # ======================================================
    # Uncalibrated
    # ======================================================
    probs = F.softmax(logits, dim=1)
    results["uncalibrated"] = {
        "accuracy": accuracy(probs, labels),
        "nll": nll(probs, labels),
        "ece": ece(probs, labels),
    }

    # ======================================================
    # Temperature Scaling
    # ======================================================
    temperature = learn_temperature(logits, labels, device=device)
    logits_ts = apply_temperature(logits, temperature)
    probs_ts = F.softmax(logits_ts, dim=1)

    results["temperature_scaling"] = {
        "temperature": float(temperature),
        "accuracy": accuracy(probs_ts, labels),
        "nll": nll(probs_ts, labels),
        "ece": ece(probs_ts, labels),
    }

    # ======================================================
    # Adaptive Batch Calibration
    # ======================================================
    logits_abc = adaptive_batch_calibration(
        logits=logits,
        labels=labels,
        batch_size=args.batch_size,
    )
    probs_abc = F.softmax(logits_abc, dim=1)

    results["adaptive_batch_calibration"] = {
        "accuracy": accuracy(probs_abc, labels),
        "nll": nll(probs_abc, labels),
        "ece": ece(probs_abc, labels),
    }

    # ======================================================
    # Neural Temperature Scaling (Deep Learning Baseline)
    # ======================================================
    nts_model = train_neural_temperature_scaler(
        logits=logits,
        labels=labels,
        device=device,
    )

    logits_nts = apply_neural_temperature_scaling(
        logits=logits,
        model=nts_model,
        device=device,
    )
    probs_nts = F.softmax(logits_nts, dim=1)

    results["neural_temperature_scaling"] = {
        "accuracy": accuracy(probs_nts, labels),
        "nll": nll(probs_nts, labels),
        "ece": ece(probs_nts, labels),
    }

    # ======================================================
    # Save outputs
    # ======================================================
    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    save_metrics_table(results, output_file.parent)

    logger.info("Evaluation complete")
    logger.info(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
