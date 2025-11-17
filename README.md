# Animal Image Classification

A deep learning project for classifying animal images using transfer learning with pre-trained CNN models. The system achieves high accuracy in classifying images into 3 animal categories using state-of-the-art deep learning architectures.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Usage](#usage)
- [Results](#results)
- [Technologies Used](#technologies-used)
- [Notebooks](#notebooks)

## 🎯 Overview

This project implements an animal image classification system using transfer learning techniques. The model is trained on a dataset containing images of 3 different animal classes, leveraging pre-trained deep learning models (ResNet, VGG) to achieve high classification accuracy.

The project includes:
- Multiple model architectures for comparison (ResNet50, ResNet101V2, VGG16, VGG19)
- Data augmentation techniques to improve model generalization
- Comprehensive model evaluation with confusion matrices and classification reports
- Model checkpointing and early stopping for optimal training

## ✨ Features

- 🧠 **Transfer Learning**: Utilizes pre-trained models (ResNet101V2, ResNet50, VGG19, VGG16) for feature extraction
- 📊 **Data Augmentation**: Implements rotation, shifting, zooming, and flipping to increase dataset diversity
- 🎯 **High Accuracy**: Achieves ~93-94% test accuracy on animal classification
- 📈 **Model Evaluation**: Comprehensive evaluation with confusion matrices and classification reports
- 💾 **Model Checkpointing**: Saves best model during training based on validation loss
- 🔄 **Early Stopping**: Prevents overfitting with early stopping callback
- 📉 **Learning Rate Scheduling**: Adaptive learning rate reduction for better convergence

## 📁 Project Structure

```
Animal-Image-Classification/
│
├── train_model.ipynb                             # Main training notebook
├── train_model_v2.ipynb                          # Alternative training version
├── evaluate_model.ipynb                          # Model evaluation notebook
├── evaluate_model_alt.ipynb                      # Alternative evaluation notebook
├── requirements.txt                              # Python dependencies
└── README.md                                    # Project documentation
```

## 💻 System Requirements

### Software:
- **Python**: Version 3.8 or higher
- **Jupyter Notebook** or **JupyterLab**: For running notebooks
- **CUDA** (Optional): For GPU acceleration (recommended for faster training)

### Hardware:
- **RAM**: Minimum 8GB (16GB recommended)
- **Storage**: Minimum 5GB free space for datasets and models
- **GPU** (Optional): NVIDIA GPU with CUDA support for faster training

## 🚀 Installation

### Step 1: Clone or Download the Project
```bash
# If you have Git
git clone <repository-url>

# Or download ZIP file and extract
```

### Step 2: Install Required Packages

Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

Install dependencies using requirements.txt:
```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install tensorflow numpy matplotlib scikit-learn opencv-python tqdm jupyter
```

### Step 3: Prepare Dataset

Organize your dataset in the following structure:
```
data/
├── train/
│   ├── class1/
│   ├── class2/
│   └── class3/
├── val/
│   ├── class1/
│   ├── class2/
│   └── class3/
└── test/
    ├── class1/
    ├── class2/
    └── class3/
```

### Step 4: Run the Notebooks

1. Start Jupyter Notebook:
```bash
jupyter notebook
```

2. Open the desired notebook:
   - `train_model.ipynb` for full training pipeline
   - `evaluate_model.ipynb` for model evaluation

3. Update the dataset paths in the notebook cells to match your local directory structure

## 📊 Dataset

The project uses an animal image dataset with the following characteristics:
- **Training set**: 40,409 images
- **Validation set**: 10,007 images
- **Test set**: 3,199 images
- **Number of classes**: 3 animal categories
- **Image size**: 224x224 pixels (RGB)

### Data Augmentation

The training pipeline includes the following augmentation techniques:
- Rotation: ±20 degrees
- Width/Height shift: ±20%
- Shear transformation: ±20%
- Zoom: ±20%
- Horizontal flip: Enabled
- Rescaling: 1/255 normalization

## 🏗️ Model Architecture

### Base Models Used:
1. **ResNet101V2**: Primary model achieving best results
2. **ResNet50**: Alternative ResNet architecture
3. **VGG19**: VGG architecture variant
4. **VGG16**: Lighter VGG architecture

### Custom Architecture:

The model uses transfer learning with the following structure:
```
Input (224x224x3)
    ↓
Pre-trained Base Model (ResNet101V2/VGG/etc.)
    ↓
Global Average Pooling
    ↓
Dense Layer (512 units, ReLU, L2 regularization)
    ↓
Batch Normalization
    ↓
Dropout (0.6)
    ↓
Output Layer (3 units, Softmax)
```

### Training Configuration:
- **Optimizer**: Adam (learning rate: 0.001)
- **Loss Function**: Categorical Crossentropy
- **Batch Size**: 64
- **Epochs**: 40 (with early stopping)
- **Callbacks**:
  - Early Stopping (patience: 10, min_delta: 0.01)
  - Model Checkpoint (saves best model)
  - Reduce Learning Rate on Plateau (factor: 0.5, patience: 3)

## 📖 Usage

### Training a New Model

1. Open `train_model.ipynb`
2. Update dataset paths in the first cells
3. Select your desired base model (ResNet101V2, ResNet50, VGG19, or VGG16)
4. Run all cells to train the model
5. The best model will be saved as `best_model.keras`

### Evaluating a Trained Model

1. Open `evaluate_model.ipynb`
2. Load your trained model:
```python
model = load_model("path/to/best_model.keras")
```
3. Run the evaluation cells to get:
   - Test accuracy
   - Confusion matrix
   - Classification report

### Making Predictions

```python
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model
import numpy as np

# Load model
model = load_model("best_model.keras")

# Load and preprocess image
img = load_img("path/to/image.jpg", target_size=(224, 224))
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Make prediction
predictions = model.predict(img_array)
predicted_class = np.argmax(predictions, axis=1)
confidence = np.max(predictions)
```

## 📈 Results

### Model Performance:

- **Test Accuracy**: ~93.84% - 94.38%
- **Validation Accuracy**: ~94.43%
- **Training Accuracy**: ~97.03%

### Best Model:
- **Architecture**: ResNet101V2 with custom top layers
- **Test Accuracy**: 93.84%
- **Training Strategy**: Transfer learning with fine-tuning of last 80 layers

## 🛠️ Technologies Used

### Deep Learning Framework:
- **TensorFlow**: Version 2.x
- **Keras**: High-level neural network API

### Pre-trained Models:
- **ResNet101V2**: Residual Network with 101 layers
- **ResNet50**: Residual Network with 50 layers
- **VGG19**: Visual Geometry Group with 19 layers
- **VGG16**: Visual Geometry Group with 16 layers

### Data Processing:
- **NumPy**: Numerical computing
- **OpenCV**: Image processing
- **PIL/Pillow**: Image loading and manipulation

### Visualization & Analysis:
- **Matplotlib**: Plotting and visualization
- **Scikit-learn**: Model evaluation metrics

### Utilities:
- **tqdm**: Progress bars
- **Jupyter Notebook**: Interactive development environment

## 📓 Notebooks

### Main Notebooks:

1. **train_model.ipynb**
   - Complete training pipeline
   - Multiple model architectures (ResNet101V2, ResNet50, VGG19, VGG16)
   - Full evaluation metrics
   - Model comparison and training history visualization

2. **train_model_v2.ipynb**
   - Alternative training implementation
   - Similar architecture with variations
   - Different training configurations

3. **evaluate_model.ipynb**
   - Model evaluation on test set
   - Test set predictions
   - Confusion matrix visualization
   - Classification report

4. **evaluate_model_alt.ipynb**
   - Alternative evaluation notebook
   - Additional model validation
   - Different evaluation metrics

## 📝 Notes

- Ensure you have sufficient disk space for the dataset and saved models
- Training on GPU significantly speeds up the process (recommended)
- Adjust batch size based on available memory
- The model uses ImageNet pre-trained weights for transfer learning
- Data augmentation helps prevent overfitting and improves generalization
- Early stopping prevents unnecessary training and overfitting

## 🔧 Troubleshooting

### Common Issues:

1. **Out of Memory Error**:
   - Reduce batch size (e.g., from 64 to 32 or 16)
   - Use smaller image size (e.g., 128x128 instead of 224x224)

2. **Slow Training**:
   - Enable GPU acceleration if available
   - Reduce number of trainable layers
   - Use smaller base model (VGG16 instead of ResNet101V2)

3. **Low Accuracy**:
   - Increase training data
   - Adjust data augmentation parameters
   - Fine-tune more layers of the base model
   - Adjust learning rate

4. **Import Errors**:
   - Ensure all required packages are installed
   - Check Python version compatibility (3.8+)

## 📄 License

This project is for educational purposes.

---

**Note**: This project demonstrates the application of transfer learning for image classification tasks. The models can be adapted for other classification problems by modifying the number of output classes and dataset structure.

