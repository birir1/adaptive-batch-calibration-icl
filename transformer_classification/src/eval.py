# src/eval.py
import torch
from transformers import AutoModelForSequenceClassification
from src.preprocess import load_and_tokenize
from src.config import MODEL_DIR, DEVICE, OUTPUT_DIR

def evaluate():
    train_loader, test_loader = load_and_tokenize()
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(DEVICE)
    model.eval()

    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)
            
            logits = model(input_ids, attention_mask=attention_mask).logits
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    logits_tensor = torch.cat(all_logits)
    labels_tensor = torch.cat(all_labels)

    OUTPUT_DIR.mkdir(exist_ok=True)
    torch.save(logits_tensor, OUTPUT_DIR / "logits.pt")
    torch.save(labels_tensor, OUTPUT_DIR / "labels.pt")
    print(f"[INFO] Saved logits and labels to {OUTPUT_DIR}")

if __name__ == "__main__":
    evaluate()
