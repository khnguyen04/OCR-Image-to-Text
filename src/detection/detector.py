"""
Document detector — Stage 1 of the receipt OCR pipeline.

Uses YOLOv11 (ultralytics) when a model checkpoint is provided.
Falls back to OpenCV contour-based detection otherwise.
"""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path

try:
    from ultralytics import YOLO as _YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False


class DocumentDetector:
    """
    Detect document/receipt boundaries in an image.

    Args:
        model_path: Path to a YOLOv11 `.pt` weights file.
                    If ``None`` or the file doesn't exist, falls back to
                    OpenCV contour-based detection.
        conf: Confidence threshold for YOLO predictions.
    """

    def __init__(self, model_path: str | None = None, conf: float = 0.5):
        self.conf = conf
        self._model = None

        if model_path and Path(model_path).exists():
            if not _YOLO_AVAILABLE:
                raise ImportError(
                    "ultralytics is required for YOLO detection.\n"
                    "Run: pip install ultralytics"
                )
            self._model = _YOLO(model_path)
            print(f"[DocumentDetector] Loaded YOLO model from {model_path}")
        else:
            print("[DocumentDetector] No YOLO weights found — using OpenCV contour fallback.")

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, image: np.ndarray) -> list[np.ndarray]:
        """
        Detect document corners in the image.

        Args:
            image: BGR image as a numpy array.

        Returns:
            List of corner arrays, each of shape ``(4, 2)`` — ``[x, y]`` per point.
            Ordered roughly as (top-left, top-right, bottom-right, bottom-left).
            Returns an empty list if nothing is detected.
        """
        if self._model is not None:
            return self._detect_yolo(image)
        return self._detect_contour(image)

    # ── YOLO detection ────────────────────────────────────────────────────────

    def _detect_yolo(self, image: np.ndarray) -> list[np.ndarray]:
        results = self._model(image, conf=self.conf, verbose=False)
        corners_list: list[np.ndarray] = []

        for r in results:
            # Prefer segmentation masks (more precise corners)
            if r.masks is not None:
                for mask_xy in r.masks.xy:
                    corners = self._approx_quad(mask_xy.astype(np.float32))
                    if corners is not None:
                        corners_list.append(corners)
            # Fall back to bounding boxes
            elif r.boxes is not None:
                for box in r.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = box
                    corners_list.append(
                        np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
                    )
        return corners_list

    # ── OpenCV contour fallback ───────────────────────────────────────────────

    def _detect_contour(self, image: np.ndarray) -> list[np.ndarray]:
        """
        Classic edge-detection → largest 4-corner contour approach.
        Returns the full-image corners if no suitable contour is found.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blur, 75, 200)

        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for cnt in contours[:10]:
            peri = cv2.arcLength(cnt, closed=True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, closed=True)
            if len(approx) == 4:
                return [approx.reshape(4, 2).astype(np.float32)]

        # Fallback: entire image
        h, w = image.shape[:2]
        print("[DocumentDetector] No 4-corner contour found — using full image bounds.")
        return [np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)]

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _approx_quad(points: np.ndarray) -> np.ndarray | None:
        """Approximate a polygon mask to its convex 4-corner hull."""
        hull = cv2.convexHull(points.reshape(-1, 1, 2))
        peri = cv2.arcLength(hull, closed=True)
        approx = cv2.approxPolyDP(hull, 0.02 * peri, closed=True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
        return None
