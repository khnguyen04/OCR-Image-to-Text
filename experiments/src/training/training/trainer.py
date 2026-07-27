import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class Trainer:
    """
    Training loop manager for the OCR model.

    Args:
        model (nn.Module): The OCRModel instance.
        optimizer: PyTorch optimizer.
        device (str | torch.device): Device to train on.
        pad_token_id (int): Token ID used for padding (ignored in loss).
    """

    def __init__(self, model: nn.Module, optimizer, device, pad_token_id: int = 0):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)

    def train_epoch(self, dataloader: DataLoader) -> float:
        """Run one training epoch, returning the mean loss."""
        self.model.train()
        total_loss = 0.0

        for images, labels, masks in dataloader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Teacher forcing: feed all but last token as input,
            # predict all but first token as target.
            tgt_input = labels[:, :-1]
            tgt_output = labels[:, 1:]

            # Padding mask for the decoder input
            tgt_key_padding_mask = (tgt_input == 0)  # True where pad

            logits = self.model(images, tgt_input, tgt_key_padding_mask)
            # logits: (B, T-1, vocab_size)
            B, T, V = logits.shape
            loss = self.criterion(
                logits.reshape(B * T, V),
                tgt_output.reshape(B * T),
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / len(dataloader)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> float:
        """Run evaluation over a dataloader, returning the mean loss."""
        self.model.eval()
        total_loss = 0.0

        for images, labels, masks in dataloader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            tgt_input = labels[:, :-1]
            tgt_output = labels[:, 1:]
            tgt_key_padding_mask = (tgt_input == 0)

            logits = self.model(images, tgt_input, tgt_key_padding_mask)
            B, T, V = logits.shape
            loss = self.criterion(
                logits.reshape(B * T, V),
                tgt_output.reshape(B * T),
            )
            total_loss += loss.item()

        return total_loss / len(dataloader)
