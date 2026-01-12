import argparse
import os
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.utils.logging import get_logger
from src.utils.batching import create_batches
from src.utils.data import load_parquet_dataset

logger = get_logger(__name__)

def run_inference(texts, model, tokenizer, batch_size, device):
    logits_all = []

    model.eval()
    with torch.no_grad():
        for batch in tqdm(create_batches(texts, batch_size)):
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt"
            ).to(device)

            outputs = model(**enc)
            logits_all.append(outputs.logits.cpu())

    return torch.cat(logits_all, dim=0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    logger.info(f"Loading dataset: {args.dataset}")
    df = load_parquet_dataset(f"data/{args.dataset}.parquet")

    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("Processed dataset must contain 'text' and 'label' columns")

    texts = df["text"].tolist()
    labels = torch.tensor(df["label"].values)

    logger.info(f"Dataset size: {len(texts)}")
    logger.info(f"Classes: {labels.unique().numel()}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=labels.unique().numel()
    ).to(device)

    logger.info("Running inference...")
    logits = run_inference(texts, model, tokenizer, args.batch_size, device)

    torch.save(logits, f"{args.output_dir}/logits.pt")
    torch.save(labels, f"{args.output_dir}/labels.pt")

    logger.info(f"Saved logits: {logits.shape}")

if __name__ == "__main__":
    main()
