# 🎵 Messy Mashup: Audio Genre Classification with AST & CNNs

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![Lightning](https://img.shields.io/badge/-Pytorch%20Lightning-792ee5?logo=pytorch-lightning&logoColor=white)](https://www.pytorchlightning.ai/)

## 🚀 Project Overview
This project targets the **Jan 2026 DLGenAI "Messy Mashup" Challenge**. The goal is to classify 30-second audio mashups into 10 musical genres. The primary difficulty lies in a significant **domain gap**: the test data consists of mixed stems (vocals, drums, bass, etc.) overlaid with heavy environmental noise from the **ESC-50 dataset**.

### Key Results
* **Top Score:** **0.973+ Macro F1** (Audio Spectrogram Transformer)
* **Architectures Explored:** AST (Transformer), EfficientNet-B0 (CNN), and a Custom 5-block CNN.
* **Data Strategy:** Engineered a "Megaset" of 14,000+ augmented audio chunks to solve severe overfitting.

---

## 🛠️ Tech Stack & Architecture

### 1. Data Pipeline & "Megaset"
To bridge the gap between clean training samples and noisy test data, I synthesized a custom training distribution:
* **Synthetic Mashups:** 10,000+ chunks created by mixing stems with random ESC-50 noise (SNR 5 to 15).
* **Pseudo-Labeling:** Re-integrated 449 high-confidence test predictions (>95%) into the training loop.
* **Augmentations:** Applied **SpecAugment** (Time/Frequency masking) and **Mixup** ($\alpha=0.2$) for robust regularization.

### 2. Model Zoo
| Model | Type | Logic | Macro F1 |
| :--- | :--- | :--- | :--- |
| **AST** | Transformer | Global attention on spectrogram patches; captures long-range temporal dependencies. | **0.97327** |
| **EfficientNet-B0** | CNN | Pre-trained on ImageNet; uses Depthwise Separable Convolutions to isolate textures. | 0.94974 |
| **Custom CNN** | CNN (Scratch) | 5-block architecture designed to learn local frequency patterns from scratch. | 0.90574 |

---

## 🧩 Technical Implementation

### Feature Extraction (Patchification)
Instead of standard text tokenization, this project uses **Spectrogram Patchification**.
1.  **Audio to Image:** 16kHz waveforms are converted to 128-bin Mel-spectrograms via `librosa`.
2.  **Patching:** The `ASTFeatureExtractor` splits the 2D spectrogram into 16x16 overlapping patches, allowing the Transformer to attend to localized acoustic events.

### Training Strategies
* **Soft Freeze-Thaw:** Differential learning rates for the AST backbone ($2e^{-5}$) vs. the classification head ($1e^{-4}$).
* **TTA (Test-Time Augmentation):** Averaging predictions across multiple temporal crops of the 30-second audio files to ensure stability.
* **Optimization:** AdamW optimizer with a Cosine Annealing schedule.

---

## 📈 Challenges & Solutions
* **Overfitting:** Solved by shifting from "pure" audio to a noisy "Megaset" and implementing heavy Dropout (0.5).
* **Engineering Bottlenecks:** Resolved Kaggle DataLoader deadlocks by optimizing `num_workers` and bypassed PyTorch 2.6 security errors during checkpoint loading.

---

## 🔮 Future Work: The Ensemble
The roadmap involves a **Hard-Voting Ensemble**. Since CNNs ("local listeners") and Transformers ("global listeners") make different mathematical errors, blending their prediction probabilities will likely push the F1 score beyond **0.99**.