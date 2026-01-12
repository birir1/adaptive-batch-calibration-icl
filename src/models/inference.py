import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM


class LLMInferenceEngine:
    def __init__(self, model_name=None, model=None, tokenizer=None, verbalizers=None):
        if model is not None:
            self.model = model
            self.tokenizer = tokenizer
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.float16,
            )

        self.model.eval()
        self.verbalizers = verbalizers or ["Yes", "No"]
        self.verbalizer_ids = self._encode_verbalizers()

    def _encode_verbalizers(self):
        ids = []
        for v in self.verbalizers:
            toks = self.tokenizer.encode(" " + v, add_special_tokens=False)
            if len(toks) != 1:
                raise ValueError(f"Verbalizer '{v}' must be single-token")
            ids.append(toks[0])
        return ids

    @torch.no_grad()
    def infer(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        logits = self.model(**inputs).logits[:, -1, :]
        cls_logits = logits[:, self.verbalizer_ids]

        probs = F.softmax(cls_logits, dim=-1).squeeze(0)
        entropy = -(probs * torch.log(probs + 1e-12)).sum()

        return {
            "probs": probs.cpu(),
            "entropy": entropy.cpu(),
            "label": self.verbalizers[probs.argmax().item()],
        }


def infer_labels(engine=None, prompts=None, model=None, tokenizer=None, **_):
    if engine is None:
        engine = LLMInferenceEngine(model=model, tokenizer=tokenizer)

    outputs = [engine.infer(p) for p in prompts]

    return {
        "entropy": outputs[0]["entropy"],
        "labels": [o["label"] for o in outputs],
        "probs": torch.stack([o["probs"] for o in outputs]),
    }
