from __future__ import annotations

from dataclasses import dataclass
from typing import List

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


_SYSTEM_PROMPT = (
    "You rewrite search queries for a retrieval system. "
    "Given a user question, produce 3 short alternative search queries that help find relevant documents. "
    "Return them as a JSON array of strings, no extra text."
)


@dataclass
class QueryRewriter:
    model_name: str = "google/flan-t5-small"

    def __post_init__(self) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

    def rewrite(self, question: str) -> List[str]:
        prompt = f"{_SYSTEM_PROMPT}\n\nQuestion: {question}\nQueries:"
        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = self._model.generate(**inputs, max_new_tokens=128)
        text = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Very lightweight JSON-ish extraction; fall back to simple heuristics.
        import json

        try:
            queries = json.loads(text)
            if isinstance(queries, list):
                return [str(q).strip() for q in queries if str(q).strip()]
        except Exception:
            pass

        # Fallback: split by newline or semicolon
        parts = [p.strip("- ").strip() for p in text.splitlines() if p.strip()]
        if not parts:
            parts = [question]
        return parts[:3]

