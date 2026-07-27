import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(batch):
    """
    Custom collate function for OCRCropDataset batches.

    Pads variable-length label sequences to the same length and stacks
    images and masks into tensors.

    Args:
        batch: List of (image, label, mask) tuples from the dataset.

    Returns:
        images  (Tensor): shape (B, 3, H, W)
        labels  (Tensor): shape (B, T_max), padded with 0 (pad token)
        masks   (Tensor): shape (B, H, W)
    """
    images, labels, masks = zip(*batch)
    images = torch.stack(images, dim=0)
    labels = pad_sequence(labels, batch_first=True, padding_value=0)
    masks = torch.stack(masks, dim=0)
    return images, labels, masks
