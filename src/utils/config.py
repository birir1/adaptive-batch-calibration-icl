# src/utils/config.py
import yaml
from types import SimpleNamespace

def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)
