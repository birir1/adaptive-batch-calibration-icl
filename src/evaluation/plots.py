import os
import numpy as np
import matplotlib.pyplot as plt


def reliability_diagram(
    probs,
    labels,
    n_bins=10,
    title=None,
    save_path=None
):
    """
    Plot a reliability (calibration) diagram.

    Args:
        probs (array-like): Probabilities, shape (N,) or (N, 2)
        labels (array-like): Binary labels, shape (N,)
        n_bins (int): Number of bins
        title (str, optional): Plot title
        save_path (str, optional): If provided, save figure to this path
    """

    probs = np.asarray(probs)
    labels = np.asarray(labels)

    # If softmax output, take positive class
    if probs.ndim == 2:
        probs = probs[:, 1]

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(probs, bins) - 1

    bin_acc = []
    bin_conf = []

    for i in range(n_bins):
        mask = bin_ids == i
        if np.any(mask):
            bin_acc.append(labels[mask].mean())
            bin_conf.append(probs[mask].mean())
        else:
            bin_acc.append(0.0)
            bin_conf.append(0.0)

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    plt.bar(
        bin_conf,
        bin_acc,
        width=1 / n_bins,
        edgecolor="black",
        alpha=0.7,
        label="Model"
    )

    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.xlim(0, 1)
    plt.ylim(0, 1)

    if title is not None:
        plt.title(title)

    plt.legend()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
