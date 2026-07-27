"""
Perspective correction — Stage 2 of the receipt OCR pipeline.

Applies a 4-point homography (cv2.getPerspectiveTransform) to produce a
top-down, axis-aligned view of the detected document region.
"""

from __future__ import annotations

import cv2
import numpy as np


class PerspectiveCorrector:
    """
    Correct perspective distortion given 4 corner points.

    Usage::

        corrector = PerspectiveCorrector()
        warped = corrector.correct(image, corners)   # corners shape (4, 2)
    """

    def correct(self, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """
        Apply a perspective warp to produce a rectified document image.

        Args:
            image: BGR image, shape ``(H, W, 3)``.
            corners: Four corner points of shape ``(4, 2)`` — ``[x, y]`` each.
                     They do NOT need to be pre-ordered; this method sorts them.

        Returns:
            Warped (de-skewed) BGR image.
        """
        src = self._order_points(corners)
        dst, out_w, out_h = self._compute_destination(src)
        M = cv2.getPerspectiveTransform(
            src.astype(np.float32), dst.astype(np.float32)
        )
        warped = cv2.warpPerspective(image, M, (out_w, out_h))
        return warped

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _order_points(pts: np.ndarray) -> np.ndarray:
        """
        Sort 4 points into (top-left, top-right, bottom-right, bottom-left) order.

        Uses the sum / difference heuristic:
        - TL has the smallest ``x+y`` sum.
        - BR has the largest ``x+y`` sum.
        - TR has the smallest ``x-y`` difference.
        - BL has the largest ``x-y`` difference.
        """
        pts = pts.reshape(4, 2)
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        d = np.diff(pts, axis=1).flatten()
        rect[0] = pts[np.argmin(s)]    # top-left
        rect[2] = pts[np.argmax(s)]    # bottom-right
        rect[1] = pts[np.argmin(d)]    # top-right
        rect[3] = pts[np.argmax(d)]    # bottom-left
        return rect

    @staticmethod
    def _compute_destination(rect: np.ndarray) -> tuple[np.ndarray, int, int]:
        """
        Compute the target (flat) rectangle from the ordered corner points.

        The output width and height are set to the maximum of the two
        corresponding edge lengths to avoid losing content.
        """
        tl, tr, br, bl = rect

        width  = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
        height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))

        dst = np.array([
            [0,         0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0,         height - 1],
        ], dtype=np.float32)

        return dst, width, height
