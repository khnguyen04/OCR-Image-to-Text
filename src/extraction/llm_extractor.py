"""
LLM-based information extractor — Stage 4 (option B).

Supports two providers:
- ``"openai"``  — OpenAI Chat Completions API (GPT-4o, GPT-4o-mini, …)
- ``"ollama"``  — Local Ollama server (Mistral, LLaMA 3, Gemma, …)
"""

from __future__ import annotations

import json
import os
import re
from .base import BaseExtractor


# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are a receipt parser. Given the OCR text of a receipt, extract structured \
information and return ONLY a valid JSON object — no markdown, no explanation.

Use this exact schema:
{
  "merchant":  "<string or null>",
  "date":      "<YYYY-MM-DD or null>",
  "time":      "<HH:MM or null>",
  "items": [
    {"name": "<string>", "qty": <number>, "unit_price": <number>, "total": <number>}
  ],
  "subtotal":  <number or null>,
  "tax":       <number or null>,
  "total":     <number or null>,
  "currency":  "<ISO-4217 code or null>"
}"""


class LLMExtractor(BaseExtractor):
    """
    Information extractor powered by a Large Language Model.

    Args:
        provider: ``"openai"`` or ``"ollama"``.
        model: Model name (e.g. ``"gpt-4o-mini"``, ``"mistral"``, ``"llama3"``).
        api_key: OpenAI API key.  Falls back to the ``OPENAI_API_KEY`` env var.
        ollama_url: Base URL for the local Ollama server.

    Examples::

        # OpenAI
        ex = LLMExtractor(provider="openai", model="gpt-4o-mini")

        # Local Ollama (Mistral running on localhost)
        ex = LLMExtractor(provider="ollama", model="mistral")
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        ollama_url: str = "http://localhost:11434",
    ):
        self.provider = provider
        self.model = model

        if provider == "openai":
            try:
                from openai import OpenAI
            except ImportError as e:
                raise ImportError(
                    "openai package is required for the OpenAI provider.\n"
                    "Run: pip install openai"
                ) from e
            self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

        elif provider == "ollama":
            try:
                import requests  # noqa: F401
            except ImportError as e:
                raise ImportError(
                    "requests package is required for the Ollama provider.\n"
                    "Run: pip install requests"
                ) from e
            self._ollama_url = ollama_url.rstrip("/")

        else:
            raise ValueError(
                f"Unknown provider: {provider!r}. Choose 'openai' or 'ollama'."
            )

    # ── Public API ────────────────────────────────────────────────────────────

    def extract(self, ocr_results: list[dict], raw_text: str = "") -> dict:
        text = raw_text or "\n".join(r["text"] for r in ocr_results)
        result = self.empty_schema(text)

        try:
            raw_json = self._call_llm(text)
            parsed = json.loads(raw_json)
            parsed["raw_text"] = text
            result.update(parsed)
        except json.JSONDecodeError as e:
            result["_error"] = f"JSON parse error: {e}"
        except Exception as e:  # noqa: BLE001
            result["_error"] = str(e)

        return result

    # ── Private helpers ───────────────────────────────────────────────────────

    def _call_llm(self, text: str) -> str:
        if self.provider == "openai":
            return self._openai(text)
        return self._ollama(text)

    def _openai(self, text: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": f"Receipt OCR text:\n\n{text}"},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        return self._strip_fences(response.choices[0].message.content or "{}")

    def _ollama(self, text: str) -> str:
        import requests

        payload = {
            "model":  self.model,
            "prompt": f"{_SYSTEM_PROMPT}\n\nReceipt OCR text:\n\n{text}",
            "stream": False,
            "format": "json",
        }
        resp = requests.post(
            f"{self._ollama_url}/api/generate",
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        raw = resp.json().get("response", "{}").strip()
        return self._strip_fences(raw)

    @staticmethod
    def _strip_fences(text: str) -> str:
        """Remove optional ```json … ``` markdown fences from LLM output."""
        text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
        text = re.sub(r"\s*```$",          "", text.strip(), flags=re.MULTILINE)
        return text.strip()
