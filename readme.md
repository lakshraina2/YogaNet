# YogaNet: Closed-Loop EEG-Guided Adaptive Sleep Therapy 🧠🧘‍♂️

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=for-the-badge&logo=pytorch)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![Mobile Edge Optimized](https://img.shields.io/badge/Edge_Deployment-Snapdragon_8_Gen_2-blue.svg?style=for-the-badge)](#)

YogaNet is a state-of-the-art, closed-loop neurotechnology framework designed to classify four EEG-derived brain-state categories and deliver personalized, real-time audio therapy (inspired by Yoga Nidra). The system is engineered for extreme efficiency, operating with sub-50 ms latency on mobile edge hardware.

## 📖 Overview

Sleep disorders affect a significant portion of the global population, yet existing wearable sleep-monitoring systems are largely confined to passive classification. YogaNet bridges this gap by acting as a **closed-loop adaptive engine**. 

This repository contains the architecture and training pipelines for two generations of the model:
* **YogaNet-V1 (CNN Base):** A 12-layer multimodal Convolutional Neural Network processing synchronized 8-channel EEG and 3D Photoplethysmography (PPG) data. Evaluated on 375 hours of clinical data, achieving 94.2% accuracy.
* **YogaNet-V2 (Temporal Transformer):** An advanced sequence-to-one model utilizing Multihead Self-Attention over a rolling context window of 5 epochs. V2 specifically addresses the "Swapna-Sushupti" spectral boundary confusion by tracking the temporal trajectory of brain states while maintaining a lightweight ~1.09M parameter footprint.

---

## 🗂️ The Four-State Taxonomy

The classification head categorizes real-time physiological data into four distinct states inspired by the Mandukya framework:

1.  **Jagrat (Wake):** High-frequency Beta waves (15-30 Hz)
2.  **Swapna (REM / Light Sleep):** Slower Theta waves (4-8 Hz)
3.  **Sushupti (Deep Sleep):** High-amplitude, slow Delta waves (1-4 Hz)
4.  **Turiya (Gamma Synchrony):** Very fast Gamma oscillations (>30 Hz)

---

## 📸 Screenshots & Visualizations

Here is a look at the model's training convergence, state classification accuracy, and temporal attention mechanics:

### 1. Training Convergence
*(The model rapidly isolates frequency bands, dropping loss to near zero across epochs)*
<p align="center">
  <img src="assets/convergence_curve.png" alt="YogaNet Convergence Curve" width="700"/>
</p>

### 2. Validation Confusion Matrix
*(Perfect diagonal alignment mapping the four states: Jagrat, Swapna, Sushupti, Turiya)*
<p align="center">
  <img src="assets/confusion_matrix.png" alt="Confusion Matrix" width="600"/>
</p>

### 3. Transformer Self-Attention Heatmap
*(Visualizing the query/key weights over the 5-epoch rolling context window)*
<p align="center">
  <img src="assets/attention_heatmap.png" alt="Attention Heatmap" width="600"/>
</p>


---
