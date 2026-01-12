import os
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
import csv

from src.calibration.temperature_scaling import learn_temperature, apply_temperature
from src.calibration.adaptive_batch import adaptive_batch_calibration
# Neural temperature scaling is optional; remove if not available
try:
    from src.calibration.neural_temperature import neural_temperature_scaling
    USE_NEURAL = True
except ModuleNotFoundError:
    USE_NEURAL = False

from src.evaluation.reliability import plot_reliability_diagram


def save_plot(probs, labels, filepath):
    """
    Save a reliability diagram as a PNG file.
    """
    fig = plot_reliability_diagram(probs, labels)  # returns matplotlib.figure.Figure
    if fig is not None:
        fig.savefig(filepath)
        plt.close(fig)


def save_metrics_table(metrics, filepath):
    """
    Save calibration metrics (dict) to CSV.
    """
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "Temperature", "ECE"])
        for method, values in metrics.items():
            writer.writerow([method, values.get("temperature", ""), values.get("ece", "")])


def compute_ece(probs, labels, n_bins=15):
    """
    Compute Expected Calibration Error (ECE).
    """
    probs = np.array(probs)
    labels = np.array(labels)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    ece = 0.0
    for bin_lower in np.linspace(0, 1, n_bins, endpoint=False):
        bin_upper = bin_lower + 1.0 / n_bins
        mask = (confidences > bin_lower) & (confidences <= bin_upper)
        if np.any(mask):
            acc = np.mean(predictions[mask] == labels[mask])
            conf = np.mean(confidences[mask])
            ece += np.abs(acc - conf) * np.sum(mask) / len(labels)
    return ece


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--logits_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    logits_dir = Path(args.logits_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load logits and labels
    logits = torch.load(logits_dir / "logits.pt")
    labels = torch.load(logits_dir / "labels.pt")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logits = logits.to(device)
    labels = labels.to(device)

    # Store metrics for saving
    metrics = {}

    # -------------------------
    # Uncalibrated
    # -------------------------
    probs_uncal = torch.softmax(logits, dim=1).cpu().numpy()
    save_plot(probs_uncal, labels.cpu().numpy(), output_dir / "uncalibrated.png")
    metrics["Uncalibrated"] = {"ece": compute_ece(probs_uncal, labels.cpu().numpy())}

    # -------------------------
    # Temperature Scaling
    # -------------------------
    temperature = learn_temperature(logits, labels)  # no 'device' argument
    probs_temp = apply_temperature(logits, temperature).cpu().numpy()
    save_plot(probs_temp, labels.cpu().numpy(), output_dir / "temperature_scaling.png")
    metrics["Temperature Scaling"] = {
        "temperature": float(temperature),
        "ece": compute_ece(probs_temp, labels.cpu().numpy()),
    }

    # -------------------------
    # Adaptive Batch Calibration
    # -------------------------
    probs_abc = adaptive_batch_calibration(logits, labels, batch_size=args.batch_size).cpu().numpy()
    save_plot(probs_abc, labels.cpu().numpy(), output_dir / "adaptive_batch_calibration.png")
    metrics["Adaptive Batch Calibration"] = {
        "ece": compute_ece(probs_abc, labels.cpu().numpy())
    }

    # -------------------------
    # Neural Temperature Scaling (optional)
    # -------------------------
    if USE_NEURAL:
        probs_neural = neural_temperature_scaling(logits, labels).cpu().numpy()
        save_plot(probs_neural, labels.cpu().numpy(), output_dir / "neural_temperature_scaling.png")
        metrics["Neural Temperature Scaling"] = {
            "ece": compute_ece(probs_neural, labels.cpu().numpy())
        }

    # Save metrics table
    save_metrics_table(metrics, output_dir / "calibration_metrics.csv")

    print(f"[INFO] Plots and metrics saved in {output_dir}")


if __name__ == "__main__":
    main()
