"""
infer.py – Entry-point script for running OCR inference on an image.

Usage:
    python infer.py --image path/to/image.jpg --checkpoint checkpoints/ocr_best.pt
"""

import argparse
import torch

from src.data.tokenizer import Tokenizer
from src.models.ocr_model import OCRModel
from src.inference.pipeline import OCRFullPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="OCR Inference")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument(
        "--checkpoint", default="checkpoints/ocr_best.pt",
        help="Path to model checkpoint (.pt file)",
    )
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--max-len", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    tokenizer = Tokenizer()
    model = OCRModel(vocab_size=tokenizer.vocab_size)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)
    model.eval()

    pipeline = OCRFullPipeline()
    text = pipeline.image_to_text(
        args.image, model, device,
        beam_width=args.beam_width,
        max_len=args.max_len,
    )
    print("Predicted text:")
    print(text)


if __name__ == "__main__":
    main()
