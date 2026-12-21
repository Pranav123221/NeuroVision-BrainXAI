# 🧠 NeuroVision-BrainXAI
### Explainable Deep Learning for Brain MRI Tumor Classification

# 🧠 NeuroVision-BrainXAI

<p align="center">
  <img src="https://placehold.co/1200x450/071426/00D9FF?text=NEUROVISION+%7C+BRAIN+XAI&font=montserrat" width="100%" alt="NeuroVision BrainXAI banner"/>
</p>

<p align="center">
  <b>Explainable Deep Learning for Brain MRI Tumor Classification</b>
</p>

<p align="center">
  An AI-powered brain MRI analysis platform combining Deep Learning, Computer Vision and Explainable AI.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow" />
  <img src="https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Deep%20Learning-CNN%20%7C%20ResNet50-purple" />
  <img src="https://img.shields.io/badge/Explainable%20AI-Grad--CAM-brightgreen" />
</p>

---

## 🧠 Project Overview

<p align="center">
  <b>An AI-powered brain MRI analysis platform combining Deep Learning, Computer Vision and Explainable AI.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow" />
  <img src="https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Deep%20Learning-CNN%20%7C%20ResNet50-purple" />
  <img src="https://img.shields.io/badge/Explainable%20AI-Grad--CAM-brightgreen" />
  <img src="https://img.shields.io/badge/Status-Research%20Project-success" />
</p>

---

## 🧠 Project Overview

**NeuroVision-BrainXAI** is an interactive deep learning-based brain MRI classification and explainability platform designed to explore how AI models identify brain tumor categories from MRI images.

The platform integrates custom Convolutional Neural Networks (CNN), Transfer Learning with ResNet50, and Grad-CAM visualization to provide both model predictions and visual explanations.

Rather than presenting predictions as black-box outputs, the platform helps users explore model behavior, confidence scores, evaluation results, and image regions influencing predictions.

### 🔬 Core Objective

To build an integrated AI research platform that combines:

- Multi-class brain MRI image classification.
- Deep learning model comparison.
- Explainable AI using Grad-CAM.
- Model evaluation and performance analysis.
- Batch image prediction.
- Prediction history and analytics.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🧠 Multi-Class Classification | Predicts four brain MRI categories |
| ⚡ Custom CNN | Lightweight custom deep learning architecture |
| 🔬 ResNet50 | Transfer learning-based classification |
| 🔍 Grad-CAM | Visual explanation of model predictions |
| 📊 Model Evaluation | Performance metrics and evaluation visualizations |
| 🖼️ MRI Analysis | Interactive single-image analysis |
| 📦 Batch Prediction | Analyze multiple MRI images |
| 📈 Analytics Dashboard | Explore prediction trends and distributions |
| 🗂️ Prediction History | Review previously generated predictions |
| 🧪 Experiment Lab | Interactive model experimentation |
| 📁 Dataset Explorer | Explore MRI dataset information |

---

## 🧬 Classification Categories

The platform supports four MRI image categories:

| Class | Description |
|---|---|
| Glioma | Glioma tumor category |
| Meningioma | Meningioma tumor category |
| No Tumor | MRI images categorized as no tumor |
| Pituitary | Pituitary tumor category |

---

## ⚙️ System Architecture

```mermaid
flowchart TD
    A["MRI Image Upload"] --> B["Image Preprocessing"]
    B --> C["Image Resizing & Normalization"]
    C --> D{"Model Selection"}
    D --> E["Custom CNN"]
    D --> F["ResNet50"]
    E --> G["Classification Output"]
    F --> G
    G --> H["Predicted Class & Confidence"]
    G --> I["Grad-CAM Explainability"]
    I --> J["Heatmap Visualization"]
    H --> K["Streamlit Dashboard"]
    J --> K
    K --> L["History & Analytics"]
```

### 🔎 Explainable AI Pipeline

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize image regions that contribute to a model's class prediction.

```mermaid
flowchart LR
    A["Input MRI"] --> B["CNN Feature Maps"]
    B --> C["Gradient Computation"]
    C --> D["Importance Weights"]
    D --> E["Activation Heatmap"]
    E --> F["MRI + Grad-CAM Overlay"]
```

This visualization helps users inspect model attention patterns. It does not establish clinical evidence or prove that a prediction is medically correct.

---

## 🤖 Deep Learning Models

### 1. Custom CNN

A custom Convolutional Neural Network developed for brain MRI image classification.

**Highlights:**
- Convolutional feature extraction.
- Hierarchical image representation.
- Multi-class classification.
- Lightweight model architecture.

Model file: `models/custom_cnn.keras`

### 2. ResNet50

A ResNet50-based transfer learning model used for MRI image classification.

**Highlights:**
- Residual learning architecture.
- Deep feature extraction.
- Transfer learning-based approach.
- Multi-class prediction.

Model file: `models/resnet50.keras`

### Model Comparison

| Parameter | Custom CNN | ResNet50 |
|---|---|---|
| Architecture | Custom CNN | ResNet50 |
| Learning approach | Deep Learning | Transfer Learning |
| Model format | Keras | Keras |
| Model file | `custom_cnn.keras` | `resnet50.keras` |
| Model size | ~4.9 MB | ~209 MB |

*Model sizes are approximate. Performance metrics will be added after verified evaluation.*

---

## 📊 Model Evaluation

The platform includes a dedicated model evaluation section for analyzing classification performance.

Evaluation areas include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Class-wise performance
- Model comparison

**Important:** Actual evaluation values should be reported from the model evaluation results, not assumed from prediction confidence.

---

## 🖥️ Application Modules

| Module | Purpose |
|---|---|
| Dashboard | Platform overview |
| MRI Analysis | Single MRI image prediction |
| Batch Prediction | Multiple MRI image analysis |
| Explainable AI | Grad-CAM visual explanations |
| Model Evaluation | Model performance evaluation |
| Dataset Explorer | Dataset exploration |
| Experiment Lab | Model experimentation |
| Prediction History | Historical prediction records |
| Analytics Dashboard | Prediction analytics and visualizations |

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV, Pillow |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Machine Learning Utilities | Scikit-learn |
| Web Application | Streamlit |
| Model Format | Keras |
| Version Control | Git, GitHub |
| Large Model Storage | Git LFS |

---

## 📂 Project Structure

```text
NeuroVision-BrainXAI/
│
├── models/
│   ├── custom_cnn.keras
│   └── resnet50.keras
│
├── pages/
│   ├── 01_Dashboard.py
│   ├── 02_MRI_Analysis.py
│   ├── 03_Batch_Prediction.py
│   ├── 04_Explainable_AI.py
│   ├── 05_Model_Evaluation.py
│   ├── 06_Dataset_Explorer.py
│   ├── 07_Experiment_Lab.py
│   ├── 08_Prediction_History.py
│   └── 09_Analytics_Dashboard.py
│
├── results/
├── outputs/
├── assets/
│
├── app.py
├── utils.py
├── gradcam.py
├── theme.py
├── test_models.py
│
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

---

## 🚀 Installation & Setup

### Prerequisites

- Python 3.x
- Git
- Git LFS

### Step 1: Clone Repository

```bash
git clone https://github.com/Pranav123221/NeuroVision-BrainXAI.git
```

```bash
cd NeuroVision-BrainXAI
```

### Step 2: Set Up Git LFS

The ResNet50 model is stored using Git Large File Storage (LFS).

```bash
git lfs install
git lfs pull
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run Application

```bash
streamlit run app.py
```

Open the local application in your browser using the URL displayed in the terminal.

---

## 📸 Application Preview

> Screenshots will be added here after capturing the final application interface.

| Dashboard | MRI Analysis |
|---|---|
| Add dashboard screenshot | Add MRI analysis screenshot |

| Explainable AI | Analytics Dashboard |
|---|---|
| Add Grad-CAM screenshot | Add analytics screenshot |

---

## 📚 Dataset

The project uses the **Brain Tumor MRI Dataset** by Masoud Nickparvar, available on Kaggle.

Dataset: [Brain Tumor MRI Dataset – Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

The dataset contains MRI images organized into four classification categories.

---

## 🔮 Future Improvements

- U-Net-based brain tumor segmentation.
- Improved model optimization and inference efficiency.
- Additional explainability methods.
- Advanced model benchmarking.
- Enhanced deployment and scalability.
- More comprehensive evaluation and validation.

---

## ⚠️ Medical Disclaimer

**NeuroVision-BrainXAI is an educational and research-oriented project.**

It is not a clinically validated medical device and must not be used for medical diagnosis, treatment decisions, or emergency medical decisions.

Model predictions and confidence scores do not represent verified diagnostic accuracy. Always consult qualified healthcare professionals for medical interpretation.

---

## 👨‍💻 Author

**Pranav Sharma**

AI/ML Developer | Deep Learning | Explainable AI

- GitHub: [@Pranav123221](https://github.com/Pranav123221)
- LinkedIn: [Pranav Sharma](https://www.linkedin.com/in/pranav-sharma-333b67338/)
- Hugging Face: [PranavDeployer221](https://huggingface.co/PranavDeployer221)

---

<p align="center">
  <b>🧠 Exploring the intersection of Artificial Intelligence, Deep Learning and Medical Imaging.</b>
</p>

<p align="center">
  If you find this project interesting, consider giving it a ⭐ on GitHub!
</p>
