# 🐶 Dog Breed Classification using EfficientNetV2

## 📄 Demo Preview

A PDF demonstration of the working Streamlit application is included:
[View Demo PDF](screenshots/ss1.pdf)

## 📌 Overview
This project implements a deep learning–based image classification system capable of identifying the breed of a dog from an input image.

A transfer learning approach using **EfficientNetV2** (pretrained on ImageNet) is combined with a carefully designed fine-tuning strategy to achieve high accuracy on a challenging fine-grained classification task.

## 🎯 Problem Statement
**Goal:** Given an image of a dog, predict its breed among **120 different dog breeds**.

Dog breed classification is a difficult fine-grained computer vision task due to:
* **Strong visual similarity** between related breeds.
* **Subtle differences** in facial structure and fur texture.
* **High variation** in lighting, pose, and background clutter.

## 📂 Dataset
* **Source:** [Kaggle Dog Breed Identification](https://www.kaggle.com/c/dog-breed-identification)
* **Total Classes:** 120
* **Images:** ~20,000 labeled images
* **Characteristics:** Contains real-world variations and class imbalance, making it suitable for evaluating fine-grained image recognition models.

## 🧠 Model Architecture

### Backbone
* **Model:** EfficientNetV2 (ImageNet weights)
* **Input Resolution:** 384 × 384 × 3

### Classification Head
The custom head is designed to learn high-level breed-specific features while maintaining generalization:

```text
[ EfficientNetV2 Backbone ]
          ↓
GlobalAveragePooling2D
          ↓
BatchNormalization
          ↓
Dense (1024, ReLU)
          ↓
BatchNormalization
          ↓
Dropout
          ↓
Dense (512, ReLU)
          ↓
BatchNormalization
          ↓
Dropout
          ↓
Dense (120 classes, Softmax)
```

## ⚙️ Training Strategy

Training was performed in two distinct stages to maximize stability and accuracy.

### 🔹 Stage 1: Feature Extraction
* **Status:** EfficientNetV2 backbone **frozen**.
* **Trainable:** Only the classification head.
* **Optimizer:** Adam (LR: `1e-4`).
* **Purpose:** Learn task-specific features without disturbing pretrained ImageNet representations.

### 🔹 Stage 2: Fine-Tuning
* **Status:** Selective unfreezing of the top EfficientNet blocks (approx. last 30 layers).
* **Batch Normalization:** **All Batch Normalization layers were frozen.**
* **Optimizer:** Low learning rate (≤ `1e-6`).
* **Key Insight:** BatchNorm freezing was critical to maintain stable training when using small batch sizes during fine-tuning.

### 🔧 Techniques Used
* Transfer Learning & Fine-tuning
* Batch Normalization Freezing
* Data Augmentation, Regularization, Dropout
* Learning Rate Scheduling & Early Stopping
* `tf.data` optimized input pipelines

## 📊 Results

The model demonstrates strong generalization capabilities with minimal overfitting.

| Metric | Value |
| :--- | :--- |
| **Training Accuracy** | ~94% |
| **Validation Accuracy** | **94.7%** |
| **Overfitting Status** | Minimal |

### 🔍 Key Observations
> * Fine-tuning too many layers reduced performance due to feature drift.
> * Selective unfreezing produced the best results.
> * **BatchNorm freezing significantly improved fine-tuning stability.**
> * EfficientNetV2 pretrained features transfer exceptionally well to animal classification tasks.

## 📁 Project Structure

```bash
dog-breed-classification/
│
├── notebook.ipynb             # Training and analysis notebook
├── README.md                  # Project documentation
│
├── classifier/
│   ├── final_model.keras      # Trained model file
│   ├── class_names.npy        # Class labels
│   ├── app.py                 # Streamlit application
│   └── requirements.txt       # Python dependencies
│
└── demo_screenshots/          # Images for README/Demo
    ├── prediction1.png
    └── prediction2.png
```
🖥️ Demo
A lightweight Streamlit app is included to visualize inference.

Features:

Upload any dog image.

Predict breed with confidence scores.

Display Top-3 predictions.

🛠 Technologies Used
Core: Python, NumPy, Pandas

DL Framework: TensorFlow / Keras

Visualization: Matplotlib

Interface: Streamlit

Hardware: Kaggle GPU

✅ Conclusion
This project demonstrates an end-to-end deep learning workflow, including dataset preprocessing, transfer learning, fine-tuning strategy design, and inference pipeline implementation.

Achieving 94.7% validation accuracy on a 120-class fine-grained classification dataset highlights the effectiveness of EfficientNetV2 combined with disciplined training practices.
