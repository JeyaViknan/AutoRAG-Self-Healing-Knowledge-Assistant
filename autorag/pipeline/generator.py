from __future__ import annotations

from dataclasses import dataclass

import httpx
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from autorag.backend.config import settings


GEN_PROMPT = (
    "You are a knowledge assistant.\n"
    "Answer the user's question strictly using ONLY the provided context.\n"
    "If the answer is not present in the context, say that the information is not available.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)


@dataclass
class AnswerGenerator:
    def __post_init__(self) -> None:
        if settings.generator_backend == "transformers":
            self._tokenizer = AutoTokenizer.from_pretrained(settings.transformers_generator_model)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(settings.transformers_generator_model)
        else:
            self._client = httpx.Client(timeout=30.0)

    def generate(self, question: str, context: str) -> str:
        prompt = GEN_PROMPT.format(context=context, question=question)
        if settings.generator_backend == "transformers":
            inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            outputs = self._model.generate(**inputs, max_new_tokens=512)
            return self._tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        else:
            # Minimal OpenAI-compatible call; user can wire to their own gateway.
            headers = {"Authorization": f"Bearer {settings.openai_api_key}"} if settings.openai_api_key else {}
            payload = {
                "model": settings.openai_model,
                "messages": [
                    {"role": "system", "content": "You are a helpful knowledge assistant."},
                    {"role": "user", "content": prompt},
                ],
            }
            resp = self._client.post("https://api.openai.com/v1/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

