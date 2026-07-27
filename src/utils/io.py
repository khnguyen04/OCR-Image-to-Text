"""File I/O helpers for the receipt OCR pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def load_image(path: str) -> np.ndarray:
    """
    Load an image from disk as a BGR numpy array.

    Raises:
        FileNotFoundError: If the file does not exist or cannot be read.
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return img


def save_image(image: np.ndarray, path: str) -> None:
    """Save a BGR numpy array to disk, creating parent directories if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(path, image)


def save_json(data: dict, path: str) -> None:
    """
    Save a dict to a JSON file with pretty-printing (2-space indent).

    Creates parent directories automatically.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"JSON saved → {path}")


def load_json(path: str) -> dict:
    """Load a JSON file and return its contents as a dict."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
