import torch
from PIL import Image


class ResizeWithAspectRatioAndPad:
    """
    Resize an image while preserving aspect ratio and pad to target size.

    Returns both the resized/padded image and a binary mask indicating
    where the original content is (1) vs padding (0).
    """

    def __init__(
        self,
        target_size: tuple = (128, 320),
        fill_color: tuple = (0, 0, 0),
        interpolation=Image.BICUBIC,
    ):
        self.target_h, self.target_w = target_size
        self.fill_color = fill_color
        self.interpolation = interpolation

    def __call__(self, img: Image.Image):
        w, h = img.size
        scale = min(self.target_w / w, self.target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)

        img_resized = img.resize((new_w, new_h), self.interpolation)
        new_img = Image.new("RGB", (self.target_w, self.target_h), self.fill_color)
        paste_x = (self.target_w - new_w) // 2
        paste_y = (self.target_h - new_h) // 2
        new_img.paste(img_resized, (paste_x, paste_y))

        # Mask: 1 = content area, 0 = padding
        mask = torch.zeros((self.target_h, self.target_w), dtype=torch.float32)
        mask[paste_y: paste_y + new_h, paste_x: paste_x + new_w] = 1.0

        return new_img, mask
