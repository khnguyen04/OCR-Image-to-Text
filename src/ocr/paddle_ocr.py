"""PaddleOCR engine — Stage 3 (option A) of the receipt OCR pipeline."""

from __future__ import annotations

import numpy as np
from .base import BaseOCR

try:
    from paddleocr import PaddleOCR as _PaddleOCR
    _PADDLE_AVAILABLE = True
except ImportError:
    _PADDLE_AVAILABLE = False


class PaddleOCREngine(BaseOCR):
    """
    OCR engine powered by `PaddleOCR <https://github.com/PaddlePaddle/PaddleOCR>`_.

    Supports multi-language recognition and automatic angle correction.

    Args:
        lang: Language code (``"en"``, ``"ch"``, ``"fr"``, …).
        use_angle_cls: Enable text-angle classification (useful for rotated receipts).
    """

    def __init__(self, lang: str = "en", use_angle_cls: bool = True):
        if not _PADDLE_AVAILABLE:
            raise ImportError(
                "paddleocr and paddlepaddle are required.\n"
                "Run: pip install paddleocr paddlepaddle"
            )
        self._ocr = _PaddleOCR(use_angle_cls=use_angle_cls, lang=lang, show_log=False)

    def run(self, image: np.ndarray) -> list[dict]:
        """
        Run PaddleOCR on a BGR image.

        Args:
            image: BGR numpy array.

        Returns:
            List of ``{"bbox", "text", "conf"}`` dicts.
        """
        result = self._ocr.ocr(image, cls=True)
        outputs: list[dict] = []
        if result and result[0]:
            for line in result[0]:
                bbox, (text, conf) = line
                outputs.append({
                    "bbox": bbox,
                    "text": text,
                    "conf": float(conf),
                })
        return outputs
