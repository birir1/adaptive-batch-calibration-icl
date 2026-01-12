# Adaptive Batch Calibration for In-Context Learning Under Uncertainty
# Adaptive Batch Calibration for In-Context Learning

This repository contains the official implementation of **Adaptive Batch Calibration (ABC)** for improving confidence calibration in **in-context learning (ICL)** across classification and reasoning tasks.

The method dynamically adjusts calibration parameters at the batch level, enabling robustness across datasets, models, and uncertainty regimes without retraining the base model.

---

## 📌 Key Contributions

- **Adaptive Batch Calibration (ABC)** for ICL
- Supports **classification, NLI, QA, sentiment, and emotion tasks**
- Compatible with **LLMs and encoder-based models**
- Evaluated on **GLUE, SuperGLUE, AG News, GoEmotions**
- Extensive reliability, robustness, and uncertainty analysis

---

## 📁 Repository Structure

```text
adaptive-batch-calibration-icl/
│
├── src/                        # Core source code
│   ├── calibration/            # Calibration methods (ABC, TS, Dirichlet, etc.)
│   ├── evaluation/             # Metrics, reliability, robustness
│   ├── models/                 # Model & inference wrappers
│   ├── uncertainty/            # Entropy, consistency, MC sampling
│   ├── utils/                  # Data loading, configs, batching
│   └── plots/                  # Visualization utilities
│
├── configs/                    # YAML experiment configs
│   ├── adaptive_bc.yaml
│   ├── bc.yaml
│   └── gc.yaml
│
├── notebooks/                  # Dataset prep & exploratory notebooks
│
├── paper/                      # Paper assets
│   ├── figures/
│   └── tables/
│
├── run_calibration.py
├── run_real_data_calibration.py
├── run_calibration_and_plots.py
├── run_evaluation.py
│
├── requirements.txt
├── .gitignore
└── README.md
