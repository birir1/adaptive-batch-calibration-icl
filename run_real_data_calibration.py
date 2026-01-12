import os
import torch
import pandas as pd

from src.evaluation.metrics import (
    expected_calibration_error,
    adaptive_ece,
    negative_log_likelihood,
    brier_score,
)

from src.evaluation.reliability_diagrams import reliability_diagram


OUTPUTS_DIR = "outputs"
RESULTS_TABLE_DIR = "results/tables"
RESULTS_FIG_DIR = "results/figures"


def find_logits_and_labels():
    """
    Find the first directory under outputs/ that contains
    logits.pt and labels.pt
    """
    for root, _, files in os.walk(OUTPUTS_DIR):
        if "logits.pt" in files and "labels.pt" in files:
            return (
                os.path.join(root, "logits.pt"),
                os.path.join(root, "labels.pt"),
                os.path.basename(root),
            )
    raise FileNotFoundError("No logits.pt / labels.pt found under outputs/")


def accuracy_from_probs(probs, labels):
    """
    Computes accuracy from class probabilities.
    """
    preds = probs.argmax(dim=1)
    return (preds == labels).float().mean().item()


def main():
    os.makedirs(RESULTS_TABLE_DIR, exist_ok=True)
    os.makedirs(RESULTS_FIG_DIR, exist_ok=True)

    print("▶ Searching for inference outputs...")
    logits_path, labels_path, run_name = find_logits_and_labels()

    print(f"✔ Logits: {logits_path}")
    print(f"✔ Labels: {labels_path}")

    logits = torch.load(logits_path)
    labels = torch.load(labels_path)

    if logits.dim() != 2:
        raise ValueError("Logits must be of shape [N, C]")

    probs = torch.softmax(logits, dim=1)

    # ---------------- Metrics ----------------
    acc = accuracy_from_probs(probs, labels)
    ece = expected_calibration_error(probs, labels)
    aece = adaptive_ece(probs, labels)
    nll = negative_log_likelihood(probs, labels)
    brier = brier_score(probs, labels)

    print("\n▶ Calibration Metrics")
    print(f"{'ACCURACY':>15}: {acc:.6f}")
    print(f"{'ECE':>15}: {ece:.6f}")
    print(f"{'ADAPTIVE_ECE':>15}: {aece:.6f}")
    print(f"{'NLL':>15}: {nll:.6f}")
    print(f"{'BRIER':>15}: {brier:.6f}")

    # ---------------- Save CSV ----------------
    df = pd.DataFrame([{
        "MODEL": run_name,
        "ACCURACY": acc,
        "ECE": ece,
        "ADAPTIVE_ECE": aece,
        "NLL": nll,
        "BRIER": brier,
    }])

    csv_path = f"{RESULTS_TABLE_DIR}/metrics_{run_name}_unknown.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✔ Metrics saved to {csv_path}")

    # ---------------- Reliability Diagram ----------------
    reliability_diagram(probs, labels)
    print("✔ Reliability diagram generated")


if __name__ == "__main__":
    main()
