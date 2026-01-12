import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# Core Calibration Metrics
# =========================

def expected_calibration_error(probs, labels, n_bins=10):
    probs = np.asarray(probs)
    labels = np.asarray(labels)

    if probs.ndim == 2:
        probs = probs[:, 1]

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        mask = (probs > bins[i]) & (probs <= bins[i + 1])
        if mask.any():
            acc = labels[mask].mean()
            conf = probs[mask].mean()
            ece += np.abs(acc - conf) * mask.mean()

    return float(ece)


def adaptive_ece(probs, labels, n_bins=10):
    probs = np.asarray(probs)
    labels = np.asarray(labels)

    if probs.ndim == 2:
        probs = probs[:, 1]

    sorted_idx = np.argsort(probs)
    probs = probs[sorted_idx]
    labels = labels[sorted_idx]

    bin_size = len(probs) // n_bins
    ece = 0.0

    for i in range(n_bins):
        start = i * bin_size
        end = (i + 1) * bin_size if i < n_bins - 1 else len(probs)

        bin_probs = probs[start:end]
        bin_labels = labels[start:end]

        if len(bin_probs) > 0:
            acc = bin_labels.mean()
            conf = bin_probs.mean()
            ece += np.abs(acc - conf) * (len(bin_probs) / len(probs))

    return float(ece)


def negative_log_likelihood(probs, labels, eps=1e-12):
    probs = np.asarray(probs)
    labels = np.asarray(labels)

    # If probs are softmax outputs (N, 2), take positive class
    if probs.ndim == 2:
        probs = probs[:, 1]

    probs = np.clip(probs, eps, 1 - eps)

    return float(
        -np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))
    )



def brier_score(probs, labels):
    probs = np.asarray(probs)
    labels = np.asarray(labels)

    # If probs are softmax outputs (N, 2), take positive class
    if probs.ndim == 2:
        probs = probs[:, 1]

    return float(np.mean((probs - labels) ** 2))


# =========================
# Plotting Utilities
# =========================

def reliability_diagram(
    probs,
    labels,
    n_bins=10,
    title=None,
    save_path=None,
    **kwargs,   # 🔒 absorbs unexpected arguments safely
):
    probs = np.asarray(probs)
    labels = np.asarray(labels)

    if probs.ndim == 2:
        probs = probs[:, 1]

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    accs, confs = [], []

    for i in range(n_bins):
        mask = (probs > bins[i]) & (probs <= bins[i + 1])
        if mask.any():
            accs.append(labels[mask].mean())
            confs.append(probs[mask].mean())
        else:
            accs.append(0.0)
            confs.append(0.0)

    plt.figure()
    plt.plot(bin_centers, accs, marker="o", label="Accuracy")
    plt.plot(bin_centers, confs, marker="s", label="Confidence")
    plt.plot([0, 1], [0, 1], "--", color="gray")

    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    if title is not None:
        plt.title(title)

    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)

    plt.close()


# =========================
# Reporting
# =========================

def save_metrics_table(probs, labels, model_tag, dataset_name):
    metrics = {
        "ece": expected_calibration_error(probs, labels),
        "adaptive_ece": adaptive_ece(probs, labels),
        "nll": negative_log_likelihood(probs, labels),
        "brier": brier_score(probs, labels),
    }

    df = pd.DataFrame([metrics])

    os.makedirs("results/tables", exist_ok=True)
    path = f"results/tables/metrics_{model_tag}_{dataset_name}.csv"
    df.to_csv(path, index=False)

    print(f"✔ Metrics saved to: {path}")
    return path
