import os
from PIL import Image
from torch.utils.data import Dataset

from .tokenizer import Tokenizer
from .transforms import ResizeWithAspectRatioAndPad


class OCRCropDataset(Dataset):
    """
    Dataset for cropped OCR images paired with ground-truth text labels.

    Reads annotation files (.txt) from ``txt_folder`` where each line is:
        <image_filename>\\t<text>

    Corresponding images are loaded from ``img_folder``.
    """

    def __init__(self, transform, txt_folder: str, img_folder: str):
        self.data = []
        self.tokenizer = Tokenizer()
        self.transform = transform
        self.resize = ResizeWithAspectRatioAndPad()

        for txt_file in os.listdir(txt_folder):
            if txt_file.endswith(".txt"):
                txt_path = os.path.join(txt_folder, txt_file)
                with open(txt_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if "\t" not in line:
                            continue  # skip malformed lines
                        img_name, text = line.strip().split("\t", 1)
                        img_path = os.path.join(img_folder, img_name)
                        self.data.append((img_path, text))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx):
        return self._totensor(idx)

    def _totensor(self, idx):
        img_path, text = self.data[idx]
        text = self.tokenizer.encode(text)
        image = Image.open(img_path)
        image, mask = self.resize(image)
        image = self.transform(image)
        return image, text, mask
