# CNN-based Facial Emotion & Intensity Analyzer

A deep learning framework for simultaneous facial expression recognition and affective state estimation (Valence & Arousal) using Multi-Task Convolutional Neural Networks.

## Project Overview
This project implements a multi-task learning pipeline designed to analyse human facial affect from images. Unlike traditional models that only classify discrete emotions, this system predicts continuous values for **Valence** (positive/negative) and **Arousal** (calm/excited) while concurrently classifying the specific emotional state.

## Model Architectures
The project explores and compares diverse backbone architectures using Transfer Learning:
*   **VGG16**: A deep & robust feature extractor.
*   **MobileNetV2**: An efficient, lightweight architecture suitable for edge deployment.

Each model utilizes a custom multi-head design:
1.  **Classification Head**: Predicts 8 discrete emotion categories (Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger, Contempt).
2.  **Regression Heads**: Two separate streams for predicting continuous Valence and Arousal scores (-1 to +1).

## Technologies
*   **Framework**: PyTorch
*   **Computer Vision**: Torchvision (Transforms, Pre-trained Models)
*   **Data Processing**: Pandas, NumPy
*   **Visualization**: Matplotlib
*   **Evaluation**: Scikit-learn (Accuracy, F1, AUC), Scipy (Pearson's Correlation)

## Key Features
*   **Multi-Task Loss Optimization**: Jointly optimizes CrossEntropy (classification) and MSE (regression) losses.
*   **Robust Data Augmentation**: Implements `RandomResizedCrop`, `ColorJitter`, and `RandomRotation` to improve generalization.
*   **Comprehensive Metrics**:
    *   *Categorical*: Cohen's Kappa, Krippendorff's Alpha, ROC-AUC.
    *   *Continuous*: Concordance Correlation Coefficient (CCC), Sign Agreement Metric (SAGR), RMSE.

