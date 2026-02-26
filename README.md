# Handwritten OCR System (PaddleOCR)

A handwritten text recognition pipeline built on **PaddleOCR**, fine-tuned on handwritten images, wrapped in an 8-step processing pipeline with an interactive Streamlit UI.

## Project Overview

This project recognizes handwritten English text from images using PaddleOCR as the core OCR engine, fine-tuned to handle the variability of handwritten input. The pipeline covers everything from physical image quality checks through to spell correction, context verification, and output quality gating.

## OCR Engine: PaddleOCR

**PaddleOCR** (from Baidu's PaddlePaddle framework) is a production-grade OCR toolkit. The version used here is fine-tuned on handwritten image datasets to improve accuracy on cursive and printed handwriting.

### PaddleOCR Architecture

PaddleOCR (PP-OCRv4) is a three-stage pipeline:

#### 1. Text Detection — DB++ (Differentiable Binarization++)
```
Input image
  → Feature Pyramid Network (FPN) backbone
  → Probability map (per-pixel text likelihood)
  → Differentiable Binarization threshold map
  → Binary text mask → polygon bounding boxes
```
- Segmentation-based detector; outputs arbitrary-shaped (quadrilateral) bounding boxes
- Handles rotated, curved, and densely packed text regions
- Used here in **word-level mode** (`return_word_box=True`) — each word gets its own bounding box

#### 2. Text Line Orientation Classifier
- Lightweight CNN that detects 0°/180° rotation of each detected text region
- Enabled via `use_textline_orientation=True`

#### 3. Text Recognition — SVTR-LCNet (Scene Text Vision Transformer)
```
Cropped word image (variable width, fixed height)
  → LCNet CNN backbone (lightweight feature extraction)
  → SVTR Transformer encoder (global + local attention)
  → CTC head → character sequence
```
- Handles variable-width input natively
- CTC (Connectionist Temporal Classification) loss — no character-level alignment needed
- Fine-tuned on handwritten data for improved accuracy on irregular letterforms

### Key Design Choices for Handwriting
- **Word-level bounding boxes** rather than line-level, giving finer spatial control
- **Confidence score filtering** (threshold: 0.60) — low-confidence tokens are discarded
- **English character filtering** — non-alphabet detections are excluded
- **5px padding** on each word crop to preserve stroke edges

## 8-Step Pipeline

| Step | File | Responsibility |
|------|------|---------------|
| 1 | `step_01_physical_prep.py` | Blur / glare detection |
| 2 | `step_02_preprocessing.py` | Denoise, deskew, binarise, CLAHE |
| 3 | `step_03_ocr.py` | PaddleOCR inference + confidence filtering |
| 4 | `step_04_language_id.py` | Language identification |
| 5 | `step_05_spell_correction.py` | Spell correction (Claude vision or Ollama) |
| 6 | `step_06_context_verification.py` | Contextual consistency check |
| 7 | `step_07_formatting_layout.py` | Layout / line reconstruction |
| 8 | `step_08_quality_check.py` | CER / WER gating |

## Project Structure

```
ocr/
├── public/
│   ├── hybrid/
│   │   ├── streamlit_app.py        # Main Streamlit UI
│   │   ├── only_paddle.py          # PaddleOCR word-detection class
│   │   └── ground_truth/           # Reference transcriptions for eval
│   ├── step_01_physical_prep.py
│   ├── step_02_preprocessing.py
│   ├── step_03_ocr.py
│   ├── step_04_language_id.py
│   ├── step_05_spell_correction.py
│   ├── step_06_context_verification.py
│   ├── step_07_formatting_layout.py
│   ├── step_08_quality_check.py
│   ├── pipeline.py                 # Orchestrates all 8 steps
│   └── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

**Key dependencies:**
- `paddlepaddle` / `paddleocr >= 2.7`
- `opencv-python >= 4.8.0`
- `streamlit`
- `anthropic` (for Claude vision spell correction)
- `numpy`, `pillow`, `matplotlib`

## Usage

### Run the Streamlit UI

```bash
streamlit run hybrid/streamlit_app.py
```

The UI lets you:
- Upload a handwritten image
- Toggle image preprocessing
- Choose between PaddleOCR raw output or Claude vision raw OCR
- Run LLM-based spell correction (Claude vision or Ollama)
- View side-by-side raw vs corrected text

### Run the Full Pipeline

```bash
python pipeline.py
```

### Use PaddleOCR Detection Directly

```python
from hybrid.only_paddle import PaddleWordDetection

detector = PaddleWordDetection()
results = detector.detect_words('image.png', save_crops=True, output_dir='crops/')

for word_info in results['word_crops']:
    print(word_info['paddle_text'], word_info['box'])
```

## Metrics

- **Character Error Rate (CER)** — Levenshtein distance at character level
- **Word Error Rate (WER)** — Levenshtein distance at word level
- **Exact Match Accuracy** — percentage of perfectly predicted samples

Ground truth transcriptions live in `hybrid/ground_truth/`.

## Troubleshooting

**Low accuracy on cursive handwriting**
- Ensure the fine-tuned model weights are loaded (not the default printed-text weights)
- Enable preprocessing (deskew + CLAHE) in the UI sidebar

**No text detected**
- Check image resolution — PaddleOCR works best at ≥ 150 DPI
- Lower the confidence threshold in `step_03_ocr.py` (`DEFAULT_CONFIDENCE_THRESHOLD`)

**Out of memory**
- Process images in smaller crops
- Reduce input image resolution before passing to the pipeline

## Credits

- **OCR Engine:** [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (Baidu, PP-OCRv4)
- **Architecture:** DB++ detection + SVTR-LCNet recognition
- **LLM Correction:** Anthropic Claude (claude-opus-4-6)
- **Framework:** PaddlePaddle
