import torch
import torch.nn as nn

from .encoder import CNNEncoder
from .decoder import TransformerDecoder


class OCRModel(nn.Module):
    """
    End-to-end OCR model combining a CNN encoder and a Transformer decoder.

    Args:
        vocab_size (int): Vocabulary size (from Tokenizer).
        embed_dim (int): Shared embedding dimension for encoder and decoder.
        num_heads (int): Number of attention heads in the decoder.
        num_layers (int): Number of Transformer decoder layers.
        ff_dim (int): Feed-forward hidden size in the decoder.
        max_len (int): Maximum decoding sequence length.
        dropout (float): Dropout probability.
        pretrained_encoder (bool): Whether the CNN backbone uses pretrained weights.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        ff_dim: int = 1024,
        max_len: int = 1024,
        dropout: float = 0.1,
        pretrained_encoder: bool = True,
    ):
        super().__init__()
        self.encoder = CNNEncoder(embed_dim=embed_dim, pretrained=pretrained_encoder)
        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ff_dim=ff_dim,
            max_len=max_len,
            dropout=dropout,
        )

    def forward(
        self,
        images: torch.Tensor,
        tgt: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            images: Input image batch, shape (B, 3, H, W).
            tgt: Target token IDs (teacher forcing), shape (B, T).
            tgt_key_padding_mask: Padding mask for target, shape (B, T).

        Returns:
            Logits of shape (B, T, vocab_size).
        """
        memory = self.encoder(images)           # (B, S, embed_dim)
        T = tgt.size(1)
        tgt_mask = self.decoder.generate_causal_mask(T, images.device)
        logits = self.decoder(
            tgt,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        return logits
