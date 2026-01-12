"""
Verbalizers for classification tasks.

This file defines the mapping from dataset/task names
to natural language label tokens used in ICL prompts
and likelihood-based inference.

IMPORTANT:
- Labels include a leading space (" yes") for decoder-only LMs
- Label order is fixed and must be consistent everywhere
"""

from typing import Dict, List


# --------------------------------------------------
# Verbalizer dictionary
# --------------------------------------------------

VERBALIZERS: Dict[str, List[str]] = {
    # ===============================
    # Question Answering (Binary)
    # ===============================
    "qa_superglue_boolq": [
        " yes",
        " no",
    ],

    # ===============================
    # Sentiment Analysis
    # ===============================
    "sentiment_glue_sst2": [
        " positive",
        " negative",
    ],
    "sentiment_SetFit_sst2": [
        " positive",
        " negative",
    ],

    # ===============================
    # Natural Language Inference
    # ===============================
    "nli_glue_mnli": [
        " entailment",
        " neutral",
        " contradiction",
    ],
    "nli_glue_rte": [
        " entailment",
        " not_entailment",
    ],
    "nli_superglue_cb": [
        " entailment",
        " contradiction",
        " neutral",
    ],

    # ===============================
    # Topic Classification
    # ===============================
    "topic_classification_ag_news": [
        " world",
        " sports",
        " business",
        " science_and_technology",
    ],

    # ===============================
    # Emotion Classification
    # ===============================
    "emotion_go_emotions": [
        " admiration",
        " amusement",
        " anger",
        " annoyance",
        " approval",
        " caring",
        " confusion",
        " curiosity",
        " desire",
        " disappointment",
        " disapproval",
        " disgust",
        " embarrassment",
        " excitement",
        " fear",
        " gratitude",
        " grief",
        " joy",
        " love",
        " nervousness",
        " optimism",
        " pride",
        " realization",
        " relief",
        " remorse",
        " sadness",
        " surprise",
    ],
}


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def get_verbalizers(dataset_name: str) -> List[str]:
    """
    Get verbalizers for a dataset.

    Args:
        dataset_name: Name matching processed dataset key

    Returns:
        List of label strings

    Raises:
        KeyError if dataset is unsupported
    """
    if dataset_name not in VERBALIZERS:
        raise KeyError(
            f"No verbalizers defined for dataset '{dataset_name}'. "
            f"Available keys: {list(VERBALIZERS.keys())}"
        )
    return VERBALIZERS[dataset_name]


def num_labels(dataset_name: str) -> int:
    """
    Return number of labels for a dataset.
    """
    return len(get_verbalizers(dataset_name))
