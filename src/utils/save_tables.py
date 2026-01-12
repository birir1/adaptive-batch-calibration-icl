import pandas as pd
from pathlib import Path


def save_metrics_table(values, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([values])
    df.to_csv(output_path, index=False)

    return output_path
