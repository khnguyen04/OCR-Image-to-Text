"""
pipeline.py — End-to-end Receipt OCR Pipeline.

Pipeline stages
───────────────
  Receipt Image
        │
        ▼
  Document Detection   (YOLOv11  or  OpenCV contour)
        │
        ▼
  Perspective Correction   (OpenCV 4-point warp)
        │
        ▼
  OCR   (PaddleOCR  or  TrOCR)
        │
        ▼
  Information Extraction   (Regex  or  LLM)
        │
        ▼
  JSON Output

Usage examples
──────────────
  # Default: PaddleOCR + Regex  (no API key needed)
  python pipeline.py --image data_receipts/raw/receipt.jpg

  # Save JSON + corrected image
  python pipeline.py --image receipt.jpg --output outputs/result.json --save-corrected

  # TrOCR engine
  python pipeline.py --image receipt.jpg --ocr trocr

  # LLM extractor with OpenAI
  python pipeline.py --image receipt.jpg --extractor llm \\
         --llm-provider openai --llm-model gpt-4o-mini

  # LLM extractor with local Ollama (Mistral)
  python pipeline.py --image receipt.jpg --extractor llm \\
         --llm-provider ollama --llm-model mistral

  # YOLOv11 detection weights
  python pipeline.py --image receipt.jpg --yolo-weights checkpoints/yolov11_receipt.pt

  # Show visual comparison
  python pipeline.py --image receipt.jpg --visualize
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.detection.detector import DocumentDetector
from src.correction.perspective import PerspectiveCorrector
from src.utils.io import load_image, save_image, save_json
from src.utils.visualize import draw_detections, draw_ocr_results, show_pipeline_steps


# ── Builder helpers ───────────────────────────────────────────────────────────

def _build_ocr(args: argparse.Namespace):
    if args.ocr == "paddle":
        from src.ocr.paddle_ocr import PaddleOCREngine
        return PaddleOCREngine(lang=args.ocr_lang)
    if args.ocr == "trocr":
        from src.ocr.trocr import TrOCREngine
        return TrOCREngine(model_name=args.trocr_model)
    raise ValueError(f"Unknown OCR engine: {args.ocr!r}")


def _build_extractor(args: argparse.Namespace):
    if args.extractor == "regex":
        from src.extraction.regex_extractor import RegexExtractor
        return RegexExtractor()
    if args.extractor == "llm":
        from src.extraction.llm_extractor import LLMExtractor
        return LLMExtractor(provider=args.llm_provider, model=args.llm_model)
    raise ValueError(f"Unknown extractor: {args.extractor!r}")


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(args: argparse.Namespace) -> dict:
    sep = "=" * 60
    print(f"\n{sep}\n  Receipt OCR Pipeline\n{sep}\n")

    # ── Stage 1 · Load ────────────────────────────────────────────────────────
    print(f"[1/5] Loading image …  {args.image}")
    image = load_image(args.image)

    # ── Stage 2 · Detection ───────────────────────────────────────────────────
    backend = "YOLOv11" if (args.yolo_weights and Path(args.yolo_weights).exists()) else "OpenCV contour"
    print(f"[2/5] Document detection  ({backend}) …")

    detector = DocumentDetector(model_path=args.yolo_weights, conf=args.yolo_conf)
    corners_list = detector.detect(image)

    if not corners_list:
        print("No document found — using full image.")
        h, w = image.shape[:2]
        corners_list = [np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)]

    corners = np.array(corners_list[0], dtype=np.float32)
    detection_vis = draw_detections(image, [corners])
    print(f"Detected {len(corners_list)} region(s) — using the first.")

    # ── Stage 3 · Perspective correction ─────────────────────────────────────
    print("[3/5] Perspective correction …")
    corrector = PerspectiveCorrector()
    corrected = corrector.correct(image, corners)
    print(f"Corrected image size: {corrected.shape[1]}×{corrected.shape[0]} px")

    if args.save_corrected:
        stem = Path(args.image).stem
        corrected_path = f"data_receipts/processed/{stem}_corrected.jpg"
        save_image(corrected, corrected_path)
        print(f"Saved corrected image → {corrected_path}")

    # ── Stage 4a · OCR ────────────────────────────────────────────────────────
    print(f"[4/5] OCR  ({args.ocr}) …")
    ocr_engine  = _build_ocr(args)
    ocr_results = ocr_engine.run(corrected)
    raw_text    = "\n".join(r["text"] for r in ocr_results)

    ocr_vis = draw_ocr_results(corrected, ocr_results)
    print(f"{len(ocr_results)} text region(s) recognised.")
    print("\n  ── Raw OCR text ──────────────────────────────")
    for line in raw_text.splitlines():
        print(f"  {line}")
    print("  ──────────────────────────────────────────────\n")

    # ── Stage 4b · Information extraction ────────────────────────────────────
    print(f"[5/5] Information extraction  ({args.extractor}) …")
    extractor = _build_extractor(args)
    result    = extractor.extract(ocr_results, raw_text)
    print("Extraction complete.")

    # ── Output ────────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  JSON Output")
    print(sep)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(sep + "\n")

    if args.output:
        save_json(result, args.output)

    if args.save_vis:
        stem = Path(args.image).stem
        from src.utils.visualize import save_comparison
        save_comparison(detection_vis, corrected, ocr_vis, f"outputs/{stem}_pipeline.jpg")

    if args.visualize:
        show_pipeline_steps(detection_vis, corrected, ocr_vis)

    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Receipt OCR Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Input
    p.add_argument("--image", required=True, metavar="PATH",
                   help="Path to the receipt image")

    # Detection
    det = p.add_argument_group("Detection")
    det.add_argument("--yolo-weights", default=None, metavar="PATH",
                     help="YOLOv11 .pt weights (optional — falls back to OpenCV contour)")
    det.add_argument("--yolo-conf", type=float, default=0.5,
                     help="YOLO confidence threshold")

    # OCR
    ocr = p.add_argument_group("OCR")
    ocr.add_argument("--ocr", default="paddle", choices=["paddle", "trocr"],
                     help="OCR engine to use")
    ocr.add_argument("--ocr-lang", default="en",
                     help="PaddleOCR language code (e.g. en, ch, fr)")
    ocr.add_argument("--trocr-model", default="microsoft/trocr-base-printed",
                     help="HuggingFace TrOCR model name")

    # Extraction
    ext = p.add_argument_group("Extraction")
    ext.add_argument("--extractor", default="regex", choices=["regex", "llm"],
                     help="Information extractor")
    ext.add_argument("--llm-provider", default="openai", choices=["openai", "ollama"],
                     help="LLM provider (used when --extractor=llm)")
    ext.add_argument("--llm-model", default="gpt-4o-mini",
                     help="LLM model name (e.g. gpt-4o-mini, mistral, llama3)")

    # Output
    out = p.add_argument_group("Output")
    out.add_argument("--output", default=None, metavar="PATH",
                     help="Save extracted JSON to this file")
    out.add_argument("--save-corrected", action="store_true",
                     help="Save perspective-corrected image to data_receipts/processed/")
    out.add_argument("--save-vis", action="store_true",
                     help="Save pipeline visualisation image to outputs/")
    out.add_argument("--visualize", action="store_true",
                     help="Display pipeline visualisation in a matplotlib window")

    return p.parse_args(argv)


if __name__ == "__main__":
    run_pipeline(_parse_args())
