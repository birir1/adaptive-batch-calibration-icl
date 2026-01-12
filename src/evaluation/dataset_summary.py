import numpy as np
import pandas as pd
from typing import List


def expected_calibration_error(
    confidences: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15
):
    """
    Standard ECE implementation.
    """

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if mask.sum() == 0:
            continue

        acc = (predictions[mask] == labels[mask]).mean()
        conf = confidences[mask].mean()
        ece += (mask.sum() / len(confidences)) * abs(acc - conf)

    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray):
    """
    Multiclass Brier score.
    """
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def negative_log_likelihood(probs: np.ndarray, labels: np.ndarray, eps=1e-12):
    probs = np.clip(probs, eps, 1.0)
    return float(-np.mean(np.log(probs[np.arange(len(labels)), labels])))


def build_dataset_summary(
    model_name: str,
    dataset_name: str,
    predictions: List[int],
    probs: List[List[float]],
    confidences: List[float],
    entropies: List[float],
    labels: List[int],
    save_dir: str = "results/tables",
):
    """
    Build and save a dataset-level calibration summary table.
    """

    predictions = np.asarray(predictions)
    probs = np.asarray(probs)
    confidences = np.asarray(confidences)
    entropies = np.asarray(entropies)
    labels = np.asarray(labels)

    summary = {
        "model": model_name,
        "dataset": dataset_name,
        "num_samples": len(labels),
        "accuracy": float((predictions == labels).mean()),
        "ece": expected_calibration_error(confidences, predictions, labels),
        "brier": brier_score(probs, labels),
        "nll": negative_log_likelihood(probs, labels),
        "mean_confidence": float(confidences.mean()),
        "mean_entropy": float(entropies.mean()),
    }

    df = pd.DataFrame([summary])

    save_path = f"{save_dir}/summary_{model_name}_{dataset_name}.csv"
    df.to_csv(save_path, index=False)

    return df, save_path
