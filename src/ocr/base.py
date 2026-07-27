"""Abstract base class for all OCR engines."""

from __future__ import annotations
from abc import ABC, abstractmethod

import numpy as np


class BaseOCR(ABC):
    """
    Unified interface for OCR engines.

    Every engine must implement :meth:`run` which accepts a BGR image and
    returns a list of text regions.
    """

    @abstractmethod
    def run(self, image: np.ndarray) -> list[dict]:
        """
        Perform OCR on the image.

        Args:
            image: BGR numpy array.

        Returns:
            List of dicts with keys:

            - ``"bbox"``  — four corner points ``[[x1,y1],[x2,y1],[x2,y2],[x1,y2]]``
            - ``"text"``  — recognised text string
            - ``"conf"``  — confidence score in ``[0, 1]``
        """
        ...

    def get_full_text(self, image: np.ndarray) -> str:
        """Convenience: run OCR and return all recognised text joined by newlines."""
        return "\n".join(item["text"] for item in self.run(image))
