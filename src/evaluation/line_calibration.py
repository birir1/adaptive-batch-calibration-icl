import numpy as np
import matplotlib.pyplot as plt
from typing import List


def compute_rolling_accuracy(
    confidences: List[float],
    predictions: List[int],
    labels: List[int],
    window_size: int = 50
):
    """
    Compute rolling accuracy sorted by confidence.

    Returns:
        sorted_confidences
        rolling_accuracies
    """

    confidences = np.asarray(confidences)
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)

    # Sort by confidence
    order = np.argsort(confidences)
    confidences = confidences[order]
    predictions = predictions[order]
    labels = labels[order]

    correct = (predictions == labels).astype(float)

    rolling_acc = []
    rolling_conf = []

    for i in range(len(confidences)):
        start = max(0, i - window_size)
        end = min(len(confidences), i + window_size)

        rolling_acc.append(correct[start:end].mean())
        rolling_conf.append(confidences[i])

    return np.array(rolling_conf), np.array(rolling_acc)


def plot_line_calibration(
    confidences: List[float],
    predictions: List[int],
    labels: List[int],
    model_name: str,
    dataset_name: str,
    save_dir: str = "results/figures",
    window_size: int = 50,
):
    """
    Save confidence vs rolling accuracy line plot.
    """

    x_conf, y_acc = compute_rolling_accuracy(
        confidences, predictions, labels, window_size
    )

    plt.figure(figsize=(6, 6))
    plt.plot(x_conf, y_acc, label="Model calibration", linewidth=2)
    plt.plot([0, 1], [0, 1], "--", label="Perfect calibration")

    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title(f"Line Calibration\n{model_name} — {dataset_name}")
    plt.legend()
    plt.grid(alpha=0.3)

    save_path = f"{save_dir}/line_calibration_{model_name}_{dataset_name}.png"
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()

    return save_path
