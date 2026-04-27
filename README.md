# Oncology-Data-Pipeline
Reproducible deep‑learning pipeline for histopathology image classification using the BreakHis breast cancer dataset. Includes preprocessing scripts, model architecture (EfficientNet‑V2‑S), training logic, prediction interface, and sample Grad‑CAM/heatmap outputs.



Overview

This repository contains a fully reproducible, research‑grade deep‑learning pipeline for automated breast cancer histopathology classification. The system integrates leakage‑free dataset construction, EfficientNet‑V2‑S–based modeling, explainable inference, and a clinical‑style Gradio interface, forming an end‑to‑end workflow suitable for computational pathology research, model prototyping, and educational demonstration.
The pipeline is engineered to reflect best practices in medical machine learning, including patient‑level data isolation, deterministic preprocessing, modular training logic, and transparent interpretability via Grad‑CAM.



1. Dataset Preparation - prepare_breakhis2.py

Histopathology datasets often contain multiple images per patient, making naïve train/validation splits vulnerable to patient‑level data leakage. This script constructs a rigorously partitioned dataset that preserves the integrity of downstream evaluation.

Key Capabilities

- Recursively parses the raw BreakHis directory structure
- Extracts patient identifiers from heterogeneous filename patterns
- Groups images by patient to prevent cross‑contamination
- Performs a patient‑level train/validation split
- Materializes a clean directory structure:



2. Model Architecture & Training - best_cancer_model.py

This module defines the full training pipeline, including model architecture, optimization strategy, and interpretability utilities.

Model

- EfficientNet‑V2‑S backbone
- Fine‑tuned for binary histopathology classification
- Designed for high representational efficiency on small‑to‑medium medical dataset

Training Logic

- Cross‑entropy loss
- Adam optimizer with learning‑rate scheduling
- Validation accuracy tracking
- Automatic checkpointing of the best model:

Interpretability Tools

- generate_gradcam()
- overlay_heatmap()
These functions enable pixel‑level visualization of model attention, supporting clinical interpretability and error analysis.

Outcome

A trained, exportable model checkpoint and reusable Grad‑CAM utilities.



3. Trained Model Checkpoint - best_cancer_model.pt

The repository includes the final trained model weights (EfficientNet‑V2‑S), stored separately for reproducibility and ease of inference.

Characteristics

- Contains weights only
- Loaded by both predict.py and app3.py
- Must match the architecture defined in best_cancer_model.py

Outcome

A portable, ready‑to‑use model for inference and demonstration.



4. Inference Backend - predict.py

This script implements deterministic, production‑style inference for a single histopathology image.



Responsibilities

- Load the trained model checkpoint
- Apply the exact preprocessing transforms used during training
- Perform forward inference
- Compute:
- Predicted class (benign/malignant)
- Confidence score
- Grad‑CAM heatmap
- Return results in a structured, UI‑friendly format

Outcome

A clean, modular inference function suitable for integration into applications or batch‑processing pipelines.



5. Clinical‑Style User Interface - app3.py
   
A lightweight Gradio interface provides an accessible, clinician‑friendly environment for interacting with the model.

Features

- Drag‑and‑drop image upload
- Automatic invocation of predict()
- Displays:
- Predicted class
- Confidence score
- Grad‑CAM overlay
- Optional raw heatmap
- Clean white/blue aesthetic inspired by clinical software

Outcome

A polished, portfolio‑ready demonstration of model behavior and interpretability.



6. End‑to‑End Pipeline Flow

This architecture reflects a complete ML product lifecycle:

- Data ingestion
- Data cleaning
- Leakage‑free splitting
- Model training
- Model export
- Inference backend
- Front‑end UI
- Explainability (Grad‑CAM)
   
