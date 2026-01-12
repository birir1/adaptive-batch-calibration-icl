from datasets import load_dataset
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split
from pathlib import Path
from tqdm import tqdm

# Enable tqdm progress for datasets
tqdm.pandas()

def load_and_tokenize(dataset_name, tokenizer_name="bert-base-uncased", test_size=0.1):
    """
    Load a dataset from parquet, split if needed, and tokenize.
    
    Args:
        dataset_name (str): Key name of dataset to load.
        tokenizer_name (str): Transformers tokenizer name.
        test_size (float): Fraction of training data to use for validation if missing.

    Returns:
        train_ds, val_ds: torch-ready datasets
        tokenizer: HuggingFace tokenizer
    """

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Base path for processed data (adjust dynamically)
    base_path = Path(__file__).parent.parent / "data" / "processed"

    dataset_paths = {
        "qa_superglue_boolq": base_path / "qa_superglue_boolq.parquet",
        "topic_classification_ag_news": base_path / "topic_classification_ag_news.parquet",
        "nli_glue_mnli": base_path / "nli_glue_mnli.parquet",
        "go_emotions": base_path / "emotion_go_emotions.parquet"
        # Add more datasets here
    }

    if dataset_name not in dataset_paths:
        raise ValueError(f"Dataset {dataset_name} not configured!")

    dataset_file = dataset_paths[dataset_name]

    if not dataset_file.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_file}")

    # Load parquet dataset
    ds = load_dataset("parquet", data_files=str(dataset_file))

    # If validation split doesn't exist, create it
    if "train" in ds and "validation" not in ds:
        train_ds, val_ds = train_test_split(ds["train"], test_size=test_size, shuffle=True)
        ds = {"train": train_ds, "validation": val_ds}

    # Tokenization function
    def tokenize_fn(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True)

    # Use tqdm for progress
    ds["train"] = ds["train"].map(tokenize_fn, batched=True, batch_size=128, desc="Tokenizing train")
    ds["validation"] = ds["validation"].map(tokenize_fn, batched=True, batch_size=128, desc="Tokenizing val")

    # Set torch format
    ds["train"].set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    ds["validation"].set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    return ds["train"], ds["validation"], tokenizer
