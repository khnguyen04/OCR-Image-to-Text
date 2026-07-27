# Receipt OCR Pipeline — Information Extraction (Image-to-JSON)

An end-to-end receipt information extraction system designed to convert raw receipt images into structured **JSON** format. Built with a modular 5-stage pipeline, this architecture allows seamless extensions and component swapping.

---

## 📐 Pipeline Architecture

```
                 [ Receipt Image ]
                         │
                         ▼
    1. Document Detection
       • Current: Algorithmic Edge & Contour (OpenCV)
       • Future / Optional: Fine-tuned YOLOv11 Model
                         │
                         ▼
    2. Perspective Correction
       • 4-Point Homography Transformation (OpenCV)
                         │
                         ▼
    3. Text Recognition (OCR)
       • Default: PaddleOCR (English / Multi-language)
       • Optional: TrOCR (HuggingFace Transformers)
                         │
                         ▼
    4. Information Extraction
       • Default: Rule-based Regex (Offline, Fast, Free)
       • Future / Optional: LLM (OpenAI GPT-4o / Local Ollama)
                         │
                         ▼
                 [ JSON Output ]
```

---

## 📁 Project Structure

```
OCR-Image-to-Text/
├── pipeline.py                 # Main CLI Pipeline Entry-Point
├── requirements.txt            # Dependency list with pinned versions
├── README.md                   # Project documentation
├── .gitignore
│
├── data_receipts/              # Receipt data directory (Git-ignored)
│   ├── raw/                    # PLACE YOUR RAW INPUT RECEIPT IMAGES HERE
│   └── processed/              # Corrected & cropped perspective images
│
├── checkpoints/                # Model weights directory (e.g. YOLOv11 weights)
├── outputs/                    # Exported JSON result files
│
├── experiments/                # Legacy code (Custom CNN + Transformer trained from scratch)
│
└── src/                        # Pipeline source modules
    ├── detection/              # Stage 1: Document boundary detection (YOLOv11 / OpenCV)
    ├── correction/             # Stage 2: 4-Point perspective warping (OpenCV)
    ├── ocr/                    # Stage 3: Text recognition engines (PaddleOCR / TrOCR)
    ├── extraction/             # Stage 4: Information extraction (Regex / LLM)
    └── utils/                  # Utility helpers (File I/O, Visualisation)
```

---


## 🛠 Environment & Installation

### 1. Create a Python Virtual Environment
Python version **3.11** is recommended:

```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on Linux/macOS
source venv/bin/activate
```

### 2. Install Dependencies
Dependencies are pinned in `requirements.txt` for guaranteed compatibility (especially OpenCV, NumPy, and PaddlePaddle):

```bash
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### 1. Place your input image
Put your raw receipt image inside the `data_receipts/raw/` folder:
> Example: `data_receipts/raw/sample_receipt.jpg`

### 2. Run the Pipeline (Default mode: Contour + PaddleOCR + Regex)

```bash
# Run with default sample
python pipeline.py --image data_receipts/raw/sample_receipt.jpg

# Run and save JSON output + perspective-corrected image
python pipeline.py --image data_receipts/raw/sample_receipt.jpg \
                   --output outputs/result.json \
                   --save-corrected \
                   --save-vis
```

---

## 🚀 Future Roadmap & Optional Upgrades

The pipeline currently runs 100% **offline and free of charge** using OpenCV contours, PaddleOCR, and Regex. However, the system is engineered to easily scale with advanced deep learning & LLM modules when needed:

### 1. Custom YOLOv11 Document Detector
* **Current:** Uses OpenCV edge detection and contour approximation to locate document boundaries.
* **Future Extension:** When a custom receipt dataset is available, you can train a **YOLOv11** segmentation or detection model (`yolov11_receipt.pt`), place it in `checkpoints/`, and pass it directly:
  ```bash
  python pipeline.py --image data_receipts/raw/sample.jpg --yolo-weights checkpoints/yolov11_receipt.pt
  ```

### 2. LLM-Powered Information Extraction
* **Current:** Uses `RegexExtractor` to parse dates, prices, tax, and merchant names using regular expressions.
* **Future Extension:** For highly complex, damaged, or unstructured receipts, you can switch to the `LLMExtractor` backed by OpenAI GPT-4o or a local Ollama model (e.g. Llama 3 / Mistral) for contextual parsing:
  ```bash
  # Using OpenAI GPT-4o-mini (Requires OPENAI_API_KEY)
  python pipeline.py --image data_receipts/raw/sample.jpg --extractor llm --llm-provider openai --llm-model gpt-4o-mini

  # Using Local Ollama (Fully private & local LLM)
  python pipeline.py --image data_receipts/raw/sample.jpg --extractor llm --llm-provider ollama --llm-model mistral
  ```

---

## 📊 JSON Output Schema

For example, when we use this image as input:

<img src="data_receipts/raw/receipt_00085.png" width="500">

Extracted information is structured according to the following schema:

```json
{
  "merchant": "CION BLOCK",
  "date": null,
  "time": null,
  "items": [
    {
      "name": "118 Round Wagyu 1gr",
      "price": "47.200"
    },
    {
      "name": "1 Wagyu Rice Box",
      "price": "10.000"
    }
  ],
  "subtotal": 57.2,
  "tax": null,
  "total": 57.2,
  "currency": null,
  "raw_text": "CION BLOCK\n118 Round Wagyu 1gr\n47.200\n1 Wagyu Rice Box\n10.000\nSubtotal\n57.200\nTOTAL\n57.200\nBCA\n57.200"
}
```

---

## 📜 Experiments

### Custom CNN-Transformer OCR (Research)

A from-scratch OCR model was implemented to explore sequence-based text recognition.

Result:
- Achieved limited accuracy on receipt dataset.
- Main limitations:
  - insufficient training data
  - weak generalization
  - difficult text alignment

Decision:
Replaced by PaddleOCR pretrained model for the final pipeline.
