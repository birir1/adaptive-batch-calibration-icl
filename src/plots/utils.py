# src/plots/utils.py
import torch
import numpy as np
import matplotlib.pyplot as plt

def reliability_diagram(probs, labels, n_bins=15):
    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(labels)

    bins = torch.linspace(0, 1, n_bins + 1)
    bin_lowers = bins[:-1]
    bin_uppers = bins[1:]

    bin_acc = []
    bin_conf = []

    for low, high in zip(bin_lowers, bin_uppers):
        mask = (confidences > low) & (confidences <= high)
        if mask.any():
            bin_acc.append(accuracies[mask].float().mean().item())
            bin_conf.append(confidences[mask].mean().item())
        else:
            bin_acc.append(0.0)
            bin_conf.append(0.0)

    return bin_conf, bin_acc


def plot_reliability(probs, labels, title, save_path):
    conf, acc = reliability_diagram(probs, labels)

    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.bar(conf, acc, width=0.05, alpha=0.7, edgecolor="black")
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_confidence_histogram(probs, title, save_path):
    confidences = probs.max(dim=1)[0].cpu().numpy()

    plt.figure(figsize=(5, 4))
    plt.hist(confidences, bins=20)
    plt.xlabel("Confidence")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
