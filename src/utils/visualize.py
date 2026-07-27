"""Visualisation helpers for the receipt OCR pipeline."""

from __future__ import annotations

import cv2
import numpy as np
import matplotlib.pyplot as plt


def draw_detections(image: np.ndarray, corners_list: list[np.ndarray]) -> np.ndarray:
    """
    Draw detected document corners on a copy of the image.

    Args:
        image: BGR image.
        corners_list: List of corner arrays, each shape ``(4, 2)``.

    Returns:
        BGR image with green polygons and red corner dots overlaid.
    """
    vis = image.copy()
    for corners in corners_list:
        pts = corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 220, 0), thickness=3)
        for pt in corners:
            cv2.circle(vis, tuple(pt.astype(int)), 9, (0, 0, 255), -1)
    return vis


def draw_ocr_results(image: np.ndarray, ocr_results: list[dict]) -> np.ndarray:
    """
    Draw OCR bounding boxes and recognised text on a copy of the image.

    Args:
        image: BGR image.
        ocr_results: List of ``{"bbox", "text", "conf"}`` dicts.

    Returns:
        BGR image with blue bounding boxes and text labels overlaid.
    """
    vis = image.copy()
    for item in ocr_results:
        bbox = np.array(item["bbox"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [bbox], isClosed=True, color=(255, 80, 0), thickness=2)
        origin = tuple(np.array(item["bbox"][0], dtype=int) - [0, 4])
        cv2.putText(
            vis, item["text"], origin,
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 60, 0), 1, cv2.LINE_AA,
        )
    return vis


def show_pipeline_steps(
    detection_vis: np.ndarray,
    corrected: np.ndarray,
    ocr_vis: np.ndarray,
) -> None:
    """
    Display the three main pipeline stages side-by-side using matplotlib.

    Args:
        detection_vis: Original image with detection overlays.
        corrected: Perspective-corrected document image.
        ocr_vis: Corrected image with OCR overlays.
    """
    images = [detection_vis, corrected, ocr_vis]
    titles = ["① Detection", "② Perspective Corrected", "③ OCR Results"]

    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
        ax.axis("off")

    plt.suptitle("Receipt OCR Pipeline", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()


def save_comparison(
    detection_vis: np.ndarray,
    corrected: np.ndarray,
    ocr_vis: np.ndarray,
    save_path: str,
) -> None:
    """Save the side-by-side comparison to a file instead of displaying it."""
    from pathlib import Path
    images = [detection_vis, corrected, ocr_vis]
    titles = ["Detection", "Corrected", "OCR"]
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=13)
        ax.axis("off")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Comparison saved → {save_path}")
