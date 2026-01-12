# Prompt consistency-based uncertainty
# Prompt Consistency Uncertainty (ICL-Specific)

# src/uncertainty/consistency.py
import torch
import numpy as np

@torch.no_grad()
def prompt_consistency_uncertainty(
    model,
    tokenizer,
    base_support,
    query,
    build_prompt_fn,
    label_token_ids,
    n_variants=5,
    seed=42,
    device="cuda"
):
    """
    Measures variance under different ICL example orderings.
    """

    rng = np.random.default_rng(seed)
    probs = []

    for _ in range(n_variants):
        rng.shuffle(base_support)
        prompt = build_prompt_fn(base_support, query)

        inputs = tokenizer(
            prompt,
            return_tensors="pt"
        ).to(device)

        outputs = model(**inputs)
        logits = outputs.logits[:, -1, :]
        p = torch.softmax(logits, dim=-1)

        label_p = p[:, label_token_ids]
        label_p = label_p / label_p.sum(dim=-1, keepdim=True)
        probs.append(label_p)

    probs = torch.cat(probs, dim=0)
    variance = probs.var(dim=0).mean()

    return variance
