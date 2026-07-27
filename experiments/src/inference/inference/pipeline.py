import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from src.data.tokenizer import Tokenizer
from src.data.transforms import ResizeWithAspectRatioAndPad
from src.inference.predict import beam_search_decode

try:
    from paddleocr import PaddleOCR
    _PADDLE_AVAILABLE = True
except ImportError:
    _PADDLE_AVAILABLE = False
    print("Warning: paddleocr not installed. OCRFullPipeline requires it.")


class OCRFullPipeline:
    """
    Full OCR pipeline that combines PaddleOCR text detection with the
    custom Transformer-based recognition model.

    Steps:
        1. Detect text bounding boxes in an image using PaddleOCR.
        2. Crop each bounding box.
        3. Recognise each crop with the trained OCRModel.
        4. Return the assembled text.

    Args:
        lang (str): Language code for PaddleOCR (default: 'en').
        use_angle_cls (bool): Enable angle classification in PaddleOCR.
    """

    def __init__(self, lang: str = "en", use_angle_cls: bool = True):
        if not _PADDLE_AVAILABLE:
            raise ImportError("paddleocr is required for OCRFullPipeline.")
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        self.ocr = PaddleOCR(use_angle_cls=use_angle_cls, lang=lang)
        self.tokenizer = Tokenizer()
        self.resizer = ResizeWithAspectRatioAndPad()

    # ------------------------------------------------------------------
    def get_text_boxes(self, image_path: str):
        """Return bounding boxes and raw text results from PaddleOCR."""
        result = self.ocr.ocr(image_path, cls=True)
        bboxes, texts = [], []
        for line in result[0]:
            bboxes.append(line[0])   # four corner points
            texts.append(line[1][0])  # recognised text (raw PaddleOCR output)
        return bboxes, texts

    def crop_and_transform_boxes(self, bboxes, image_path: str):
        """Crop bounding boxes from the image and apply transforms."""
        img_cv = cv2.imread(image_path)
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        image_tensors, masks = [], []
        for bbox in bboxes:
            pts = np.array(bbox, dtype=np.float32)
            x_min, y_min = int(pts[:, 0].min()), int(pts[:, 1].min())
            x_max, y_max = int(pts[:, 0].max()), int(pts[:, 1].max())
            crop = img_cv[y_min:y_max, x_min:x_max]
            pil_crop = Image.fromarray(crop)
            pil_resized, mask = self.resizer(pil_crop)
            tensor = self.transform(pil_resized)
            image_tensors.append(tensor)
            masks.append(mask)
        return image_tensors, masks

    def image_to_text(
        self,
        image_path: str,
        model,
        device,
        beam_width: int = 5,
        max_len: int = 50,
    ) -> str:
        """
        Run the full pipeline on a single image.

        Args:
            image_path (str): Path to the input image.
            model: Trained OCRModel.
            device: Torch device.
            beam_width (int): Beam search width.
            max_len (int): Maximum decoding length per crop.

        Returns:
            Concatenated predicted text from all detected text regions.
        """
        bboxes, _ = self.get_text_boxes(image_path)
        image_tensors, _ = self.crop_and_transform_boxes(bboxes, image_path)
        model.eval()
        predictions = []
        for tensor in image_tensors:
            inp = tensor.unsqueeze(0).to(device)
            text, _ = beam_search_decode(
                model, inp, self.tokenizer,
                beam_width=beam_width, max_len=max_len, device=str(device),
            )
            predictions.append(text)
        return "\n".join(predictions)
