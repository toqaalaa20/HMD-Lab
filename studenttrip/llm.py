"""Thin wrapper around the lab's Qwen3 setup (utils.MODELS)."""

from typing import Protocol


class LanguageModel(Protocol):
    def generate(self, system: str, user: str, max_new_tokens: int = 256) -> str: ...


class Qwen:
    def __init__(self, name: str = "qwen3", device: str | None = None):
        # Imported here so that everything except the model runs without torch.
        import torch
        from transformers import AutoTokenizer

        from utils import MODELS

        path, load, self._prepare = MODELS[name]
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = load(path, dtype="auto", device_map=device or ("cuda:0" if torch.cuda.is_available() else "cpu"))

    def generate(self, system: str, user: str, max_new_tokens: int = 256) -> str:
        text = self._prepare(user, self.tokenizer, [{"role": "system", "content": system}])
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        with self._torch.no_grad():
            # Greedy decoding, so that a test run can be repeated.
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None
            )
        return self.tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
