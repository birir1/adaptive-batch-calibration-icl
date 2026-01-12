import pandas as pd

def load_parquet_dataset(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return df
