import os
import torch
import matplotlib.pyplot as plt
import numpy as np


def reliability_diagram(
    probs: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 10,
    save_dir: str | None = None,
    name: str = "reliability_diagram"
):
    """
    Plots a reliability diagram (confidence vs accuracy).

    Args:
        probs (Tensor): shape [N, C] or [N]
        labels (Tensor): shape [N]
        n_bins (int): number of confidence bins
        save_dir (str, optional): directory to save figure
        name (str): filename prefix
    """

    # ---- Shape safety ----
    if probs.dim() == 1:
        confidences = probs
        predictions = (probs >= 0.5).long()
    else:
        confidences, predictions = probs.max(dim=1)

    labels = labels.long()

    confidences = confidences.detach().cpu().numpy()
    predictions = predictions.detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()

    accuracies = (predictions == labels).astype(float)

    # ---- Binning ----
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    bin_acc = np.zeros(n_bins)
    bin_conf = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)

    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if mask.any():
            bin_acc[i] = accuracies[mask].mean()
            bin_conf[i] = confidences[mask].mean()
            bin_counts[i] = mask.sum()

    # ---- Plot ----
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.bar(
        bin_centers,
        bin_acc,
        width=1 / n_bins,
        edgecolor="black",
        alpha=0.8,
        label="Accuracy"
    )
    plt.plot(bin_centers, bin_conf, marker="o", label="Confidence")

    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    # ---- Save or show ----
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        pdf_path = os.path.join(save_dir, f"{name}.pdf")
        png_path = os.path.join(save_dir, f"{name}.png")
        plt.savefig(pdf_path, bbox_inches="tight")
        plt.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"✔ Reliability diagram saved to {pdf_path}")
    else:
        plt.show()
