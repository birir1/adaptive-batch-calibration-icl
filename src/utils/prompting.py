# src/utils/prompting.py

BOOLQ_TEMPLATE = """Answer the question based on the passage.

Passage:
{passage}

Question:
{question}

Answer:"""


def format_boolq_input(input_text: str) -> str:
    """
    input_text already contains passage + question
    from preprocessing, so we keep it intact.
    """
    return input_text.strip()


def build_icl_prompt(
    support_examples,
    query_input,
    task_name="qa"
):
    """
    Builds an in-context learning prompt with verbalized labels.
    """

    prompt = ""

    for ex in support_examples:
        prompt += f"Input:\n{format_boolq_input(ex['input_text'])}\n"
        prompt += f"Answer: {ex['label_text']}\n\n"

    prompt += f"Input:\n{format_boolq_input(query_input)}\n"
    prompt += "Answer:"

    return prompt
