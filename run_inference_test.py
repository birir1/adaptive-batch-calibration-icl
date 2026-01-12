from src.models.inference import (
    LLMInferenceEngine,
    infer_labels,
)

from src.utils.prompting import build_icl_prompt
from src.utils.sampling import sample_icl_examples
import pandas as pd


def main():
    df = pd.read_parquet(
        "data/processed/qa_superglue_boolq.parquet"
    )

    support = sample_icl_examples(df, k=4, seed=42)
    query = df.iloc[10]["input_text"]
    prompt = build_icl_prompt(support, query)

    engine = LLMInferenceEngine(
        "Qwen/Qwen2.5-7B-Instruct"
    )

    out = infer_labels(
        model=engine.model,
        tokenizer=engine.tokenizer,
        prompts=[prompt],
        dataset_name="qa_superglue_boolq",
    )

    print("\nEntropy:", out["entropy"].item())
    print("Verbalizers:", out["labels"])


if __name__ == "__main__":
    main()
