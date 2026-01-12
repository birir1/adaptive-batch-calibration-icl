# src/config.py
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

# Hyperparameters
BATCH_SIZE = 32
EPOCHS = 3
LR = 2e-5
MAX_LEN = 128

# Transformer model
MODEL_NAME = "roberta-base"

# Device
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
