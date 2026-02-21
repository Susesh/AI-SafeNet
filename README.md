# AI-SafeNet Starter

A Flask-based web application for detecting AI-generated content, starting with AI vs Real face detection using CNN.

## Features

- **CNN-based Image Detection**: Classify AI-generated vs real profile images
- **Flask Web Interface**: Easy-to-use web application
- **Model Training Pipeline**: Complete training script with data augmentation

## Project Structure

```
AI-SafeNet-Starter/
├── app.py                 # Flask application
├── train_model.py         # Model training script
├── models/
│   ├── cnn_model.py       # CNN model architecture
│   └── ai_face_detector.keras  # Trained model (after training)
├── dataset/
│   ├── real_faces/        # Real face images (CelebA)
│   └── ai_faces/          # AI-generated faces (ThisPersonDoesNotExist)
├── utils/
│   ├── image_detector.py  # Image detection module
│   ├── metadata_check.py  # Metadata analysis (placeholder)
│   └── text_detector.py   # Text detection (placeholder)
├── templates/             # HTML templates
└── static/                # CSS and static files
```

## Setup

### 1. Create Virtual Environment

```bash
python -m venv venv
```

### 2. Activate Virtual Environment

**Windows:**
```powershell
venv\Scripts\Activate.ps1
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

### 3. Install Requirements

```bash
pip install -r requirements.txt
```

### 4. Prepare Dataset

1. **Real Faces** (CelebA dataset):
   - Download from: http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
   - Extract face images to `dataset/real_faces/`

2. **AI Faces** (ThisPersonDoesNotExist):
   - Collect AI-generated face images
   - Place them in `dataset/ai_faces/`

**Note**: For best results, use balanced datasets (similar number of images in each class). Recommended minimum: 1000+ images per class.

## Training the Model

Once you have your dataset ready:

```bash
python train_model.py
```

This will:
- Load and preprocess images from `dataset/real_faces/` and `dataset/ai_faces/`
- Train a CNN model with data augmentation
- Save the best model to `models/ai_face_detector.keras`
- Generate training history plots

### Training Configuration

You can modify these parameters in `train_model.py`:
- `IMG_SIZE`: Image dimensions (default: 224x224)
- `BATCH_SIZE`: Batch size (default: 32)
- `EPOCHS`: Number of training epochs (default: 50)
- `VALIDATION_SPLIT`: Validation split ratio (default: 0.2)

## Running the Application

### Start Flask Server

```bash
python app.py
```

The application will be available at `http://localhost:5000`

### Run Next.js Webapp (optional)

The webapp proxies image and text analysis to the Flask backend. Start Flask first (port 5000), then:

**Windows (PowerShell)** — use one of these (older PowerShell does not support `&&`):

```powershell
cd webapp; npm run dev
```

Or from project root:

```powershell
.\webapp\run-dev.ps1
```

**Linux / Mac / Git Bash:**

```bash
cd webapp && npm run dev
```

The webapp will be at `http://localhost:3000`.

## Model Architecture

The CNN model uses:
- **4 Convolutional Blocks** with increasing filters (64, 128, 256, 512)
- **Batch Normalization** and **Dropout** for regularization
- **Data Augmentation** (rotation, flipping, zoom, etc.)
- **Global Average Pooling** to reduce overfitting
- **Dense layers** for classification

## Usage

### Testing the Image Detector

```python
from utils.image_detector import ImageDetector

# Initialize detector
detector = ImageDetector()

# Predict on an image
result = detector.predict(image_path='path/to/image.jpg')
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## Next Steps

- [ ] Add text detection capabilities
- [ ] Implement metadata analysis
- [ ] Create web UI for image upload
- [ ] Add batch processing
- [ ] Improve model accuracy with more data

## Requirements

- Python 3.8+
- TensorFlow 2.x
- Flask
- OpenCV
- Pillow
- scikit-learn
- matplotlib

## License

[Add your license here]

