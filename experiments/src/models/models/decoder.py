import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for Transformer sequences."""

    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)             # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerDecoder(nn.Module):
    """
    Autoregressive Transformer decoder for OCR sequence generation.

    Uses cross-attention over CNN encoder features and self-attention
    over previously generated tokens.

    Args:
        vocab_size (int): Size of the character vocabulary.
        embed_dim (int): Embedding / d_model dimension.
        num_heads (int): Number of multi-head attention heads.
        num_layers (int): Number of Transformer decoder layers.
        ff_dim (int): Feed-forward hidden dimension.
        max_len (int): Maximum sequence length.
        dropout (float): Dropout rate.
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
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_enc = PositionalEncoding(embed_dim, max_len, dropout)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )
        self.fc_out = nn.Linear(embed_dim, vocab_size)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor = None,
        tgt_key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            tgt: Target token IDs, shape (B, T).
            memory: Encoder output, shape (B, S, embed_dim).
            tgt_mask: Causal mask for self-attention, shape (T, T).
            tgt_key_padding_mask: Padding mask for target, shape (B, T).

        Returns:
            Logits of shape (B, T, vocab_size).
        """
        x = self.embedding(tgt)          # (B, T, embed_dim)
        x = self.pos_enc(x)
        x = self.transformer_decoder(
            x,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        return self.fc_out(x)            # (B, T, vocab_size)

    @staticmethod
    def generate_causal_mask(sz: int, device: torch.device) -> torch.Tensor:
        """Generate an upper-triangular causal (autoregressive) mask."""
        mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()
        return mask
