# Monte Carlo uncertainty estimation
# Monte-Carlo Dropout (Epistemic Uncertainty)

# src/uncertainty/mc_sampling.py
import torch
import numpy as np

def enable_dropout(model):
    """
    Enables dropout layers during inference.
    """
    for module in model.modules():
        if module.__class__.__name__.startswith("Dropout"):
            module.train()


@torch.no_grad()
def mc_dropout_uncertainty(
    model,
    tokenizer,
    prompts,
    label_token_ids,
    n_samples=10,
    device="cuda"
):
    """
    Returns predictive variance over label probabilities.
    """

    enable_dropout(model)

    all_probs = []

    for _ in range(n_samples):
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(device)

        outputs = model(**inputs)
        logits = outputs.logits[:, -1, :]
        probs = torch.softmax(logits, dim=-1)

        label_probs = probs[:, label_token_ids]
        label_probs = label_probs / label_probs.sum(dim=-1, keepdim=True)
        all_probs.append(label_probs.unsqueeze(0))

    stacked = torch.cat(all_probs, dim=0)
    variance = stacked.var(dim=0).mean(dim=-1)

    return variance
