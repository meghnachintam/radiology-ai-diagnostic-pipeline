# Radiology AI Diagnostic Pipeline

This repository contains an end-to-end chest X-ray classification workflow built on the COVID-19 Radiography Dataset. The notebook walks through exploratory analysis, image preprocessing, deep feature extraction, classical machine-learning baselines, a fine-tuned CNN, and Grad-CAM interpretability for model inspection.

## Project Summary

The pipeline focuses on four diagnostic classes:

- COVID-19
- Normal
- Lung Opacity
- Viral Pneumonia

The workflow is designed to reflect a practical medical imaging pipeline:

- standardize heterogeneous chest X-ray images
- apply clinically safe augmentation
- split data into stratified train, validation, and test sets
- extract frozen ResNet18 embeddings for baseline models
- fine-tune a ResNet18 CNN end to end
- generate Grad-CAM heatmaps for interpretability

## Dataset

- Source: [COVID-19 Radiography Dataset on Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database?resource=download)
- Images are organized by diagnosis class and loaded from Google Drive in the notebook

## Methods

### 1. Exploratory Data Analysis

The notebook begins with class-count inspection, random image visualization, and pixel-intensity histograms to understand class balance and imaging variation across categories.

### 2. Preprocessing and Augmentation

Images are resized to `224x224` and normalized using ImageNet statistics for compatibility with pretrained CNN backbones. Training-time augmentation includes small rotations, translations, brightness and contrast jitter, and horizontal flips chosen to preserve radiological realism.

### 3. Deep Feature Extraction

A pretrained `ResNet18` backbone is used as a frozen feature extractor. The final fully connected layer is removed, producing 512-dimensional embeddings that are saved for fast experimentation with classical models.

### 4. Classical ML Baselines

The notebook evaluates multiple classifiers on extracted ResNet18 features, including:

- Logistic Regression
- Linear SVM
- RBF SVM
- Random Forest
- Gradient Boosting

Among these baselines, the notebook reports the strongest performance from the RBF SVM, with test accuracy around `91.2%`.

### 5. End-to-End CNN

A pretrained `ResNet18` is then fine-tuned directly on the chest X-ray images using transfer learning. This stage allows the convolutional filters to adapt to pathology-specific features such as opacities and spatial disease patterns.

### 6. Interpretability

The final section applies Grad-CAM to visualize the image regions that most strongly influence predictions, helping validate that the model focuses on clinically relevant anatomy instead of spurious artifacts.

## Notebook

- Main notebook: [`cxr_end_to_end_diagnostic_pipeline.ipynb`](./cxr_end_to_end_diagnostic_pipeline.ipynb)

The notebook is written for a Google Colab workflow and mounts Google Drive for dataset access and artifact storage.

## Tools and Libraries

The notebook uses:

- Python
- PyTorch
- torchvision
- scikit-learn
- NumPy
- pandas
- matplotlib
- Pillow

## Running the Project

1. Download the dataset from Kaggle.
2. Upload or connect the dataset to Google Drive in the folder structure expected by the notebook.
3. Open the notebook in Google Colab.
4. Update any Google Drive paths if needed.
5. Run the notebook cells sequentially to reproduce EDA, feature extraction, model training, evaluation, and Grad-CAM outputs.

## Repository Structure

```text
radiology-ai-diagnostic-pipeline/
├── README.md
└── cxr_end_to_end_diagnostic_pipeline.ipynb
```

## Notes

- The dataset itself is not included in this repository.
- Some notebook paths are hardcoded for Google Drive usage and may need small adjustments in another environment.
- Model performance may vary depending on training runtime, random seed, and dataset version.
