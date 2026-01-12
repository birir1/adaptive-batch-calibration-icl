import torch
from typing import List, Optional


@torch.no_grad()
def label_likelihood_entropy(
    model,
    tokenizer,
    prompts: List[str],
    label_texts: List[str],
    device: Optional[torch.device] = None,
    eps: float = 1e-12,
):
    """
    Compute sequence-level label entropy via exact label likelihoods.

    This method is robust to:
    - instruction-tuned LLMs (Qwen, LLaMA, Mistral)
    - multi-token labels
    - tokenization mismatches
    - numerical underflow (NaNs)

    Args:
        model:
            Causal language model (AutoModelForCausalLM)
        tokenizer:
            Corresponding tokenizer
        prompts:
            List of ICL prompts (strings)
        label_texts:
            Candidate label strings (e.g., [" yes", " no"])
        device:
            Torch device (auto-detected if None)
        eps:
            Numerical stability constant

    Returns:
        Tensor of shape [len(prompts)] containing entropy values
    """

    if device is None:
        device = next(model.parameters()).device

    entropies = []

    for prompt in prompts:
        # --------------------------------------------------
        # Encode prompt WITHOUT special tokens
        # (critical for causal alignment)
        # --------------------------------------------------
        prompt_enc = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(device)

        prompt_len = prompt_enc.input_ids.shape[1]
        label_logprobs = []

        # --------------------------------------------------
        # Compute log P(label | prompt) for each label
        # --------------------------------------------------
        for label in label_texts:
            label_ids = tokenizer(
                label,
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids.to(device)

            # Concatenate prompt + label
            input_ids = torch.cat(
                [prompt_enc.input_ids, label_ids], dim=1
            )

            outputs = model(
                input_ids=input_ids,
                use_cache=False,
            )

            logits = outputs.logits  # [1, T, vocab]
            logp = torch.tensor(0.0, device=device)

            # --------------------------------------------------
            # Causal scoring:
            # token i predicted at position (prompt_len + i - 1)
            # --------------------------------------------------
            for i in range(label_ids.shape[1]):
                pred_pos = prompt_len + i - 1
                token_id = label_ids[0, i]

                token_logits = logits[0, pred_pos]
                token_logp = torch.log_softmax(
                    token_logits, dim=-1
                )[token_id]

                logp = logp + token_logp

            label_logprobs.append(logp)

        label_logprobs = torch.stack(label_logprobs)

        # --------------------------------------------------
        # Safety: handle degenerate cases
        # --------------------------------------------------
        if not torch.isfinite(label_logprobs).any():
            entropies.append(torch.tensor(0.0, device=device))
            continue

        probs = torch.softmax(label_logprobs, dim=0)
        probs = torch.clamp(probs, min=eps)

        entropy = -(probs * torch.log(probs)).sum()
        entropies.append(entropy)

    return torch.stack(entropies)
