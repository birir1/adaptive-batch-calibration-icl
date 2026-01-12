import os
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from src.calibration.temperature_scaling import learn_temperature, apply_temperature
from src.calibration.adaptive_batch import adaptive_batch_calibration
from src.calibration.neural_temperature import neural_temperature_scaling
from src.evaluation.reliability import plot_reliability_diagram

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

    # Uncalibrated probabilities
    probs_uncal = torch.softmax(logits, dim=1).cpu().numpy()
    plot_reliability_diagram(probs_uncal, labels.cpu().numpy(), save_path=output_dir / "uncalibrated.png")

    # Temperature Scaling
    temperature = learn_temperature(logits, labels)  # <-- corrected
    probs_temp = apply_temperature(logits, temperature).cpu().numpy()
    plot_reliability_diagram(probs_temp, labels.cpu().numpy(), save_path=output_dir / "temperature_scaling.png")

    # Adaptive Batch Calibration
    probs_abc = adaptive_batch_calibration(logits, labels, batch_size=args.batch_size).cpu().numpy()
    plot_reliability_diagram(probs_abc, labels.cpu().numpy(), save_path=output_dir / "adaptive_batch_calibration.png")

    # Neural Temperature Scaling
    probs_neural = neural_temperature_scaling(logits, labels).cpu().numpy()
    plot_reliability_diagram(probs_neural, labels.cpu().numpy(), save_path=output_dir / "neural_temperature_scaling.png")

    print(f"[INFO] Plots saved in {output_dir}")

if __name__ == "__main__":
    main()
