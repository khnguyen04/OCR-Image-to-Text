import torch
import torch.nn as nn
from torchvision import models


class CNNEncoder(nn.Module):
    """
    CNN feature extractor based on a pretrained ResNet/VGG backbone.

    Extracts spatial feature maps from an input image and projects them
    to a specified embedding dimension for the Transformer decoder.

    Args:
        embed_dim (int): Output embedding dimension (d_model for Transformer).
        pretrained (bool): Whether to load ImageNet pretrained weights.
    """

    def __init__(self, embed_dim: int = 256, pretrained: bool = True):
        super().__init__()
        backbone = models.resnet34(pretrained=pretrained)
        # Remove the global average pool and FC layers; keep spatial features
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        # Project backbone channels → embed_dim
        self.proj = nn.Conv2d(512, embed_dim, kernel_size=1)
        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input image tensor of shape (B, 3, H, W).

        Returns:
            Feature sequence of shape (B, H'*W', embed_dim).
        """
        feat = self.features(x)          # (B, 512, H', W')
        feat = self.proj(feat)           # (B, embed_dim, H', W')
        B, C, H, W = feat.shape
        feat = feat.flatten(2)           # (B, embed_dim, H'*W')
        feat = feat.permute(0, 2, 1)     # (B, H'*W', embed_dim)
        return feat
