import os
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt

from src.models.inference import infer_labels, LLMInferenceEngine
from src.utils.verbalizers import get_verbalizers
from src.evaluation.dataset_summary import build_dataset_summary
from src.evaluation.plots import (
    plot_reliability_diagram,
    plot_confidence_histogram,
    plot_calibration_curve,
)

# =========================
# CONFIG
# =========================

MODEL_NAME = "Mistral-7B-Instruct-v0.2"
DATASET_NAME = "qa_superglue_boolq"

DATA_PATH = "data/processed/qa_superglue_boolq.parquet"

RESULTS_FIG = "results/figures"
RESULTS_TABLE = "results/tables"

MAX_SAMPLES = 500   # adjust later (e.g., 2000+)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# LOAD DATA
# =========================

df = pd.read_parquet(DATA_PATH)
df = df[df["has_label"] == True].reset_index(drop=True)

if MAX_SAMPLES is not None:
    df = df.iloc[:MAX_SAMPLES]

texts = df["input_text"].tolist()
labels = df["label"].astype(int).tolist()

print(f"Loaded {len(texts)} samples from {DATASET_NAME}")


# =========================
# LOAD MODEL
# =========================

engine = LLMInferenceEngine(
    model_name=MODEL_NAME,
    device=DEVICE,
)

verbalizers = get_verbalizers(DATASET_NAME)
print("Using verbalizers:", verbalizers)


# =========================
# INFERENCE LOOP
# =========================

all_preds = []
all_probs = []
all_confidences = []
all_entropies = []

for text in tqdm(texts, desc="Running inference"):
    out = infer_labels(
        model=engine.model,
        tokenizer=engine.tokenizer,
        prompts=[text],
        dataset_name=DATASET_NAME,
    )

    probs = out["probs"][0]
    pred = int(np.argmax(probs))
    conf = float(np.max(probs))
    entropy = float(out["entropy"][0])

    all_preds.append(pred)
    all_probs.append(probs)
    all_confidences.append(conf)
    all_entropies.append(entropy)


# =========================
# SAVE SUMMARY TABLE
# =========================

summary_df, summary_path = build_dataset_summary(
    model_name=MODEL_NAME,
    dataset_name=DATASET_NAME,
    predictions=all_preds,
    probs=all_probs,
    confidences=all_confidences,
    entropies=all_entropies,
    labels=labels,
    save_dir=RESULTS_TABLE,
)

print(f"✔ Metrics saved to: {summary_path}")


# =========================
# PLOTS
# =========================

rel_path = f"{RESULTS_FIG}/reliability_{MODEL_NAME}_{DATASET_NAME}.png"
hist_path = f"{RESULTS_FIG}/confidence_hist_{MODEL_NAME}_{DATASET_NAME}.png"
line_path = f"{RESULTS_FIG}/calibration_line_{MODEL_NAME}_{DATASET_NAME}.png"

plot_reliability_diagram(
    confidences=np.array(all_confidences),
    predictions=np.array(all_preds),
    labels=np.array(labels),
    save_path=rel_path,
)

plot_confidence_histogram(
    confidences=np.array(all_confidences),
    save_path=hist_path,
)

plot_calibration_curve(
    confidences=np.array(all_confidences),
    predictions=np.array(all_preds),
    labels=np.array(labels),
    save_path=line_path,
)

print("✔ Figures saved to:")
print(rel_path)
print(hist_path)
print(line_path)
