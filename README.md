# CRNN Handwritten OCR System

A complete Convolutional Recurrent Neural Network (CRNN) implementation for handwritten text recognition using the IAM dataset.

## Project Overview

This project implements a state-of-the-art OCR system that can recognize handwritten English text from images. The model uses:
- **CNN layers** for visual feature extraction
- **Bidirectional LSTM layers** for sequence modeling
- **CTC loss** for training without character-level alignment

## Dataset

- **Source:** IAM Handwriting Database via HuggingFace (`Teklia/IAM-line`)
- **Total Samples:** 10,373 text line images
  - Training: 6,482 samples
  - Validation: 976 samples
  - Testing: 2,915 samples
- **Vocabulary:** 79 unique characters + CTC blank token = 80 classes

## Model Architecture

**Total Parameters:** 4,713,744 (~18 MB)

### CNN Feature Extraction
```
Block 1: Conv2D(32) + MaxPool(2,2)      →    320 params
Block 2: Conv2D(64) + MaxPool(2,2)      → 18,496 params
Block 3: Conv2D(128) + BatchNorm        → 74,368 params
Block 4: Conv2D(128) + MaxPool(2,1)     → 147,584 params  (height-only pooling)
Block 5: Conv2D(256) + BatchNorm        → 296,192 params
Block 6: Conv2D(256) + MaxPool(2,1)     → 590,080 params  (height-only pooling)
Block 7: Conv2D(512) + BatchNorm        → 1,182,208 params
```

### RNN Sequence Modeling
```
Reshape + Dense(64) + Dropout(0.2)      → 131,136 params
Bidirectional LSTM 1 (256 units)        → 657,408 params
Bidirectional LSTM 2 (256 units)        → 1,574,912 params
Dense(80) with softmax                  → 41,040 params
```

### Key Design Features
- **Variable Width Input:** Handles images of any width dynamically
- **Height-Only Pooling:** Preserves horizontal resolution for text sequences
- **Bidirectional LSTM:** Captures context from both directions
- **CTC Loss:** No need for character-level alignment labels

## Project Structure

```
ocr_project/
├── config.py                   # Hyperparameters and settings
├── dataset_loader.py           # Dataset loading and preprocessing
├── data_generator.py           # Batch generation with padding
├── model.py                    # CRNN architecture
├── utils.py                    # Helper functions and metrics
├── training.py                 # Training pipeline
├── evaluation.py               # Model evaluation
├── inference.py                # Single image prediction
├── test_dataset.py             # Dataset verification
├── test_model.py               # Model verification
├── test_training.py            # Training pipeline test
├── requirements.txt            # Dependencies
├── data/                       # Cached dataset (auto-generated)
├── models/                     # Saved models
├── logs/                       # Training logs
└── outputs/                    # Results and visualizations
```

## Installation

1. Clone the repository or download the files

2. Install dependencies:
```bash
pip install -r requirements.txt
```

**Requirements:**
- tensorflow >= 2.16.0
- datasets >= 2.14.0
- pillow >= 10.0.0
- numpy >= 1.24.0
- matplotlib >= 3.7.0
- opencv-python >= 4.8.0
- python-Levenshtein >= 0.21.0

## Usage

### 1. Verify Dataset Setup

```bash
python test_dataset.py
```

This will:
- Load the IAM dataset from HuggingFace
- Build character mappings
- Test preprocessing on sample images
- Save visualizations to `outputs/`

### 2. Verify Model Architecture

```bash
python test_model.py
```

This will:
- Build the CRNN model
- Print model summary
- Test forward pass
- Verify decoding functions
- Save architecture diagram

### 3. Test Training Pipeline

```bash
python test_training.py
```

This will:
- Test data generator
- Train for 1 epoch on small subset
- Verify all components work together

### 4. Train Model

```bash
python training.py
```

**Training Features:**
- Automatic checkpointing (saves every epoch)
- Early stopping (patience=15 epochs)
- Learning rate reduction (patience=7 epochs)
- Validation evaluation after each epoch
- TensorBoard logging
- CSV logging

**Training will save:**
- `models/model_epoch_XXX.keras` - Checkpoints
- `models/best_model_cer_XX.XX.keras` - Best model by CER
- `logs/TIMESTAMP/` - Training logs
- `logs/TIMESTAMP/training_config.json` - Configuration
- `logs/TIMESTAMP/training_log.csv` - Metrics per epoch

**Monitor training with TensorBoard:**
```bash
tensorboard --logdir=logs/
```

### 5. Evaluate Model

```bash
python evaluation.py models/best_model.keras test
```

This will:
- Evaluate model on test set
- Calculate CER, WER, and accuracy
- Show sample predictions
- Perform error analysis
- Save results to `outputs/evaluation/`

**Arguments:**
- `model_path` - Path to trained model
- `test_split` - Dataset split: `test`, `validation`, or `train`

### 6. Run Inference

**Demo mode (random test samples):**
```bash
python inference.py models/best_model.keras
```

**Single image mode:**
```bash
python inference.py models/best_model.keras path/to/image.png
```

**In Python code:**
```python
from inference import OCRPredictor

# Initialize predictor
predictor = OCRPredictor('models/best_model.keras')

# Predict from image file
text, confidence = predictor.predict_image('image.png')
print(f"Predicted: {text} (Confidence: {confidence:.1f}%)")

# Predict from PIL Image
from PIL import Image
image = Image.open('image.png')
text, confidence = predictor.predict_image(image)
```

## Configuration

Edit `config.py` to modify hyperparameters:

```python
# Image settings
IMG_HEIGHT = 64                # Target image height
IMG_WIDTH = 800                # Max width (for reference)
MAX_TEXT_LENGTH = 128          # Max characters per sample

# Training settings
BATCH_SIZE = 16                # Batch size
LEARNING_RATE = 0.0005         # Initial learning rate
EPOCHS = 100                   # Maximum epochs
EARLY_STOP_PATIENCE = 15       # Early stopping patience
REDUCE_LR_PATIENCE = 7         # LR reduction patience

# Model settings
RNN_UNITS = 256                # LSTM units
DROPOUT = 0.25                 # Dropout rate

# Augmentation settings
AUG_ROTATION_RANGE = 2         # Rotation range (degrees)
AUG_SCALE_RANGE = (0.95, 1.05) # Scale range
AUG_NOISE_STD = 0.01           # Noise standard deviation
```

## Data Augmentation

Training includes these augmentations (50% probability each):
- **Rotation:** ±2 degrees
- **Scaling:** 0.95x to 1.05x
- **Gaussian Noise:** σ=0.01

Augmentation is only applied during training, not validation/testing.

## Metrics

The system evaluates models using:

1. **Character Error Rate (CER):**
   - Levenshtein distance at character level
   - Lower is better

2. **Word Error Rate (WER):**
   - Levenshtein distance at word level
   - Lower is better

3. **Exact Match Accuracy:**
   - Percentage of perfectly predicted samples
   - Higher is better

## Expected Results

After training for ~20-30 epochs on the full dataset, you should expect:
- **Training CER:** 5-10%
- **Validation CER:** 10-15%
- **Test CER:** 10-15%

Note: Results may vary based on hyperparameters and training duration.

## Troubleshooting

### Out of Memory
- Reduce `BATCH_SIZE` in `config.py`
- Reduce image dimensions (though this may hurt accuracy)

### Training Too Slow
- Reduce `EPOCHS` or use early stopping
- Train on GPU if available
- Reduce model size (fewer filters/units)

### Poor Accuracy
- Train for more epochs
- Increase model capacity
- Adjust learning rate
- Check data quality

## File Outputs

### outputs/
- `character_mappings.json` - Character ↔ index mappings
- `dataset_samples.png` - Sample dataset visualizations
- `model_summary.txt` - Model architecture details
- `evaluation/` - Evaluation results and predictions
- `inference_demo/` - Inference demo visualizations

### models/
- `model_epoch_XXX.keras` - Training checkpoints
- `best_model_cer_XX.XX.keras` - Best model by CER
- `final_model_TIMESTAMP.keras` - Final trained model

### logs/
- `TIMESTAMP/` - Training session logs
- `TIMESTAMP/training_config.json` - Training configuration
- `TIMESTAMP/training_log.csv` - Per-epoch metrics
- `TIMESTAMP/training_history.png` - Loss curves

## Technical Details

### Image Preprocessing
1. Convert to grayscale
2. Resize height to 64px (maintain aspect ratio)
3. Normalize pixel values to [-1, 1]
4. Transpose to (width, height, channels) format

### Batch Padding
- Images in each batch are padded to the maximum width in that batch
- Labels are padded to MAX_TEXT_LENGTH (128 characters)
- Padding value: -1 for images, 0 for labels

### CTC Decoding
- Greedy decoding (argmax at each timestep)
- Removes CTC blank tokens (index 0)
- Collapses consecutive duplicates

## Credits

- **Dataset:** IAM Handwriting Database (Teklia/IAM-line on HuggingFace)
- **Architecture:** Based on CRNN paper (Shi et al., 2015)
- **Framework:** TensorFlow/Keras

## License

This project is for educational purposes. Please respect the IAM dataset license terms.

## Citation

If you use this code, please cite:

```
@inproceedings{shi2015crnn,
  title={An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition},
  author={Shi, Baoguang and Bai, Xiang and Yao, Cong},
  booktitle={TPAMI},
  year={2015}
}
```
