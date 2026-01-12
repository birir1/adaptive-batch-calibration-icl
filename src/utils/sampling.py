# src/utils/sampling.py
import numpy as np

def sample_icl_examples(
    df,
    k,
    seed,
    task_name="qa"
):
    """
    Stratified sampling over label_text.
    """

    rng = np.random.default_rng(seed)
    samples = []

    label_groups = df.groupby("label_text")

    per_label = max(1, k // len(label_groups))

    for _, group in label_groups:
        idx = rng.choice(
            len(group),
            size=min(per_label, len(group)),
            replace=False
        )
        samples.extend(group.iloc[idx].to_dict("records"))

    rng.shuffle(samples)
    return samples[:k]
