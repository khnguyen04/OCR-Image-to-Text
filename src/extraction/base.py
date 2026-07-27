"""Abstract base class for information extractors."""

from __future__ import annotations
from abc import ABC, abstractmethod


class BaseExtractor(ABC):
    """
    Unified interface for structured information extraction from OCR results.

    All extractors must implement :meth:`extract` and return a dict that
    conforms to the receipt JSON schema.
    """

    @abstractmethod
    def extract(self, ocr_results: list[dict], raw_text: str = "") -> dict:
        """
        Extract structured receipt fields from OCR output.

        Args:
            ocr_results: List of ``{"bbox", "text", "conf"}`` dicts from the OCR engine.
            raw_text: Pre-joined text string (saves re-joining if already available).

        Returns:
            A JSON-serialisable dict with the receipt schema (see :meth:`empty_schema`).
        """
        ...

    @staticmethod
    def empty_schema(raw_text: str = "") -> dict:
        """Return an empty result dict conforming to the receipt JSON schema."""
        return {
            "merchant":  None,
            "date":      None,
            "time":      None,
            "items":     [],
            "subtotal":  None,
            "tax":       None,
            "total":     None,
            "currency":  None,
            "raw_text":  raw_text,
        }
