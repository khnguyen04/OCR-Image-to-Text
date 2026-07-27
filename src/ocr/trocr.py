"""TrOCR engine (HuggingFace) — Stage 3 (option B) of the receipt OCR pipeline."""

from __future__ import annotations

import numpy as np
from PIL import Image
from .base import BaseOCR

try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    import torch
    _TROCR_AVAILABLE = True
except ImportError:
    _TROCR_AVAILABLE = False


class TrOCREngine(BaseOCR):
    """
    OCR engine powered by Microsoft TrOCR via HuggingFace Transformers.

    Best for printed receipts. Processes the full image as a single block —
    no line segmentation is performed internally.

    Args:
        model_name: HuggingFace model ID.

            - ``"microsoft/trocr-base-printed"``  — fast, good for printed text
            - ``"microsoft/trocr-large-printed"`` — higher accuracy, slower
            - ``"microsoft/trocr-base-handwritten"`` — for handwritten text

        device: Torch device (``"cuda"`` or ``"cpu"``). Auto-detected if ``None``.
    """

    def __init__(
        self,
        model_name: str = "microsoft/trocr-base-printed",
        device: str | None = None,
    ):
        if not _TROCR_AVAILABLE:
            raise ImportError(
                "transformers and torch are required for TrOCR.\n"
                "Run: pip install transformers torch"
            )
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[TrOCREngine] Loading {model_name} on {self._device} …")
        self._processor = TrOCRProcessor.from_pretrained(model_name)
        self._model = (
            VisionEncoderDecoderModel.from_pretrained(model_name).to(self._device)
        )
        self._model.eval()

    def run(self, image: np.ndarray) -> list[dict]:
        """
        Run TrOCR on the full image.

        Args:
            image: BGR numpy array.

        Returns:
            A single-element list containing the full recognised text and
            a bounding box covering the entire image.
        """
        # BGR → RGB PIL image
        pil_img = Image.fromarray(image[:, :, ::-1])
        pixel_values = self._processor(
            images=pil_img, return_tensors="pt"
        ).pixel_values.to(self._device)

        with torch.no_grad():
            generated_ids = self._model.generate(pixel_values)

        text = self._processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        h, w = image.shape[:2]
        return [{
            "bbox": [[0, 0], [w, 0], [w, h], [0, h]],
            "text": text,
            "conf": 1.0,
        }]
