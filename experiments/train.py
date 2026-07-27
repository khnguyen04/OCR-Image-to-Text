"""
train.py – Entry-point script for training the OCR model.

Usage:
    python train.py

Adjust the hyperparameters and data paths at the top of this file.
"""

import torch
import torchvision.transforms as T
from torch.optim import Adam
from torch.utils.data import DataLoader, random_split

from src.data.tokenizer import Tokenizer
from src.data.dataset import OCRCropDataset
from src.training.collate import collate_fn
from src.training.trainer import Trainer
from src.models.ocr_model import OCRModel

# ── Hyperparameters ─────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
EPOCHS = 50
LR = 1e-4
EMBED_DIM = 256
NUM_HEADS = 8
NUM_LAYERS = 4
FF_DIM = 1024
MAX_LEN = 256
VAL_SPLIT = 0.1

# ── Data paths ───────────────────────────────────────────────────────────────
TXT_FOLDER = "img_texts"
IMG_FOLDER = "img_crop"
CHECKPOINT_PATH = "checkpoints/ocr_best.pt"
# ─────────────────────────────────────────────────────────────────────────────


def main():
    tokenizer = Tokenizer()

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    dataset = OCRCropDataset(
        transform=transform,
        txt_folder=TXT_FOLDER,
        img_folder=IMG_FOLDER,
    )
    print(f"Total samples: {len(dataset)}")

    val_size = int(len(dataset) * VAL_SPLIT)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=2, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=2, pin_memory=True,
    )

    model = OCRModel(
        vocab_size=tokenizer.vocab_size,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        max_len=MAX_LEN,
    )

    optimizer = Adam(model.parameters(), lr=LR)
    trainer = Trainer(model, optimizer, DEVICE, pad_token_id=tokenizer.pad_token_id)

    best_val_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        train_loss = trainer.train_epoch(train_loader)
        val_loss = trainer.evaluate(val_loader)
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"  ✓ Saved checkpoint (val_loss={val_loss:.4f})")


if __name__ == "__main__":
    main()
