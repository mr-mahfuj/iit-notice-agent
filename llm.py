"""Model interface. The agent loop only needs a callable: model(messages) -> LLMReply.

OllamaClient is the real implementation; tests inject a scripted callable instead.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import requests

logger = logging.getLogger(__name__)


class ModelError(Exception):
    """The model could not be reached or returned an unusable response."""


@dataclass
class LLMReply:
    content: str
    input_tokens: Optional[int] = None   # None when the backend does not report usage
    output_tokens: Optional[int] = None


class OllamaClient:
    def __init__(self, host: str, model: str, temperature: float = 0.3, num_ctx: int = 8192,
                 seed: Optional[int] = None, timeout_s: float = 120):
        self.host = host.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.seed = seed
        self.timeout_s = timeout_s

    def check(self) -> None:
        """Fail fast with a helpful message if Ollama is down or the model is not pulled."""
        logger.info("Ollama request GET /api/tags model=%r", self.model)
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=10)
            logger.info("Ollama response GET /api/tags status=%d", response.status_code)
            response.raise_for_status()
            names = {m.get("name", "") for m in response.json().get("models", [])}
        except (requests.RequestException, ValueError) as exc:
            logger.error("Ollama connection check failed: %r", str(exc))
            raise ModelError(f"Cannot reach Ollama at {self.host}: {exc}. Is it running? (ollama serve)") from exc
        if self.model not in names and f"{self.model}:latest" not in names:
            logger.error("Ollama model unavailable model=%r", self.model)
            raise ModelError(f"Model {self.model!r} is not available in Ollama. Run: ollama pull {self.model}")

    def __call__(self, messages: list[dict]) -> LLMReply:
        options = {"temperature": self.temperature, "num_ctx": self.num_ctx}
        if self.seed is not None:
            options["seed"] = self.seed
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",  # forces syntactically valid JSON; our schema validation does the rest
            "options": options,
        }
        logger.info("Ollama request POST /api/chat model=%r", self.model)
        try:
            response = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout_s)
            logger.info("Ollama response POST /api/chat status=%d", response.status_code)
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise ModelError(f"Ollama request failed: {exc}") from exc
        content = (data.get("message") or {}).get("content")
        if not isinstance(content, str):
            raise ModelError("Ollama response has no message content.")
        return LLMReply(content=content, input_tokens=data.get("prompt_eval_count"), output_tokens=data.get("eval_count"))
