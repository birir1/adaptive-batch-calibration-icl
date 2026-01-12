import torch
from src.evaluation.metrics import save_metrics_table
from src.evaluation.reliability_diagrams import (
    reliability_diagram,
    confidence_histogram,
)

# Dummy example (replace with real model outputs)
probs = torch.tensor([
    [0.9, 0.1],
    [0.6, 0.4],
    [0.2, 0.8],
    [0.55, 0.45],
])
labels = torch.tensor([0, 0, 1, 1])

model_name = "test_model"
dataset_name = "boolq"

table_path = save_metrics_table(
    probs, labels, model_name, dataset_name
)
fig1 = reliability_diagram(
    probs, labels, model_name=model_name, dataset_name=dataset_name
)
fig2 = confidence_histogram(
    probs, model_name=model_name, dataset_name=dataset_name
)

print("Saved table:", table_path)
print("Saved figures:", fig1, fig2)
