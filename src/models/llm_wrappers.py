# src/models/llm_wrappers.py
import torch

def get_label_token_ids(tokenizer, label_texts):
    """
    Maps labels to ALL possible token ids produced by the tokenizer.
    Handles multi-token labels correctly.
    """
    label_token_ids = {}

    for label in label_texts:
        # Common variants the model may generate
        variants = [
            label,
            " " + label,
            label.capitalize(),
            " " + label.capitalize()
        ]

        token_ids = set()
        for v in variants:
            ids = tokenizer.encode(v, add_special_tokens=False)
            for i in ids:
                token_ids.add(i)

        label_token_ids[label] = list(token_ids)

    return label_token_ids
