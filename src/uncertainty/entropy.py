import torch

__all__ = [
    "predictive_entropy",
    "label_entropy",
]


@torch.no_grad()
def predictive_entropy(probs, eps=1e-12):
    """
    Predictive entropy H[p(y|x)].

    probs: Tensor [..., C]
    """
    probs = torch.clamp(probs, min=eps)
    return -(probs * torch.log(probs)).sum(dim=-1)


@torch.no_grad()
def label_entropy(probs, label_token_ids, eps=1e-12):
    """
    Entropy over label tokens only.

    probs: Tensor [B, V]
    label_token_ids: list[int]
    """
    label_probs = probs[:, label_token_ids]

    label_probs = label_probs / label_probs.sum(
        dim=-1, keepdim=True
    ).clamp(min=eps)

    label_probs = torch.clamp(label_probs, min=eps)

    return -(label_probs * torch.log(label_probs)).sum(dim=-1)
