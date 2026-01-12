import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from torch.optim import AdamW
from .preprocess import load_and_tokenize
from .utils import get_device, get_dataloader, train_one_epoch

def train_model(dataset_name="qa_superglue_boolq", model_name="bert-base-uncased", epochs=3, batch_size=32, lr=2e-5):
    device = get_device()
    print(f"[INFO] Using device: {device}")

    # Load dataset & tokenizer
    train_ds, val_ds, tokenizer = load_and_tokenize(dataset_name, tokenizer_name=model_name)

    train_loader = get_dataloader(train_ds, batch_size=batch_size)
    val_loader = get_dataloader(val_ds, batch_size=batch_size, shuffle=False)

    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(set(train_ds['label'])))
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=lr)

    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        print(f"Train loss: {train_loss:.4f}")

if __name__ == "__main__":
    train_model()
