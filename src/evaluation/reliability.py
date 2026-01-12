import numpy as np
import matplotlib.pyplot as plt


def reliability_diagram(
    probs,
    labels,
    n_bins: int = 10,
    title: str | None = None,
    save_path: str | None = None,
):
    """
    Plot a reliability diagram (calibration curve).

    Args:
        probs (np.ndarray): predicted probabilities (N,)
        labels (np.ndarray): ground truth labels (N,)
        n_bins (int): number of bins
        title (str, optional): plot title
        save_path (str, optional): path to save figure
    """
    probs = np.asarray(probs)
    labels = np.asarray(labels)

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
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.plot(bin_conf, bin_acc, marker="o")
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")

    if title is not None:
        plt.title(title)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)

    plt.show()
