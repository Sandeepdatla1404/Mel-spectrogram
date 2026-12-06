---
title: "Presentation 1: Audio Processing Pipeline & Custom 2D CNN Classifier"
subtitle: "Principles of Machine Intelligence — Project 4 (Speech: Mel-Spectrogram)"
---

# Slide 1: Problem Statement & Motivation
- **Goal:** Classify spoken English command words from raw 1D audio waveforms using 2D time-frequency **Mel-Spectrograms** and a custom **2D CNN** built from scratch in PyTorch.
- **Dataset:** Google Speech Commands v0.02 (10-class subset: `yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`).
- **Why Mel-Spectrograms?**
  - Raw 16 kHz audio has 16,000 samples/sec with rapid phase oscillations.
  - Human hearing resolves frequencies logarithmically (Mel scale) and loudness logarithmically (decibels).
  - Converting 1D audio into a `(1, 64, 101)` 2D image turns speech recognition into local time-frequency pattern detection!

---

# Slide 2: Task 1 — Audio Processing Pipeline
1. **Load with `torchaudio` (`SPEECHCOMMANDS`):** Official train / validation / testing splits.
2. **Standardize Clip Length:**
   - Mono conversion + resampling check to `16,000 Hz`.
   - Zero-padding (right-pad) clips shorter than 1.0s; center-cropping clips > 1.0s $\rightarrow$ exact `(1, 16000)` tensor.
3. **Log-Mel Spectrogram Extraction:**
   - `n_fft = 400` (25 ms window), `hop_length = 160` (10 ms stride), `n_mels = 64`, `f_min = 20 Hz`, `f_max = 7,600 Hz`.
   - `AmplitudeToDB(top_db=80)` + per-utterance zero-mean unit-variance normalization.
   - Output image tensor shape: **`(1, 64, 101)`**.

![Task 1 Waveforms and Mel-Spectrograms](../outputs/figures/task1_waveforms_spectrograms.png)

---

# Slide 3: Dataset Split Distribution
- Balanced 10-class command subset from Speech Commands v0.02 (~30.7k training, ~3.7k validation, ~4.1k testing clips).

![Dataset Split Distribution](../outputs/figures/task1_dataset_distribution.png)

---

# Slide 4: Task 2 — Custom 2D CNN Architecture (`nn.Module`)
- Treats the `(1, 64, 101)` log-Mel spectrogram as a single-channel 2D image.
- **4 Convolutional Blocks:**
  - `Conv2d(3x3, pad=1)` $\rightarrow$ `BatchNorm2d` $\rightarrow$ `ReLU` $\rightarrow$ `MaxPool2d(2x2)` $\rightarrow$ `Dropout2d`
  - Channel progression: `1 -> 32 -> 64 -> 128 -> 256`
- **Global Average Pooling + MLP Head:**
  - `AdaptiveAvgPool2d((1, 1))` $\rightarrow$ `Linear(256, 128)` $\rightarrow$ `ReLU` $\rightarrow$ `Dropout(0.25)` $\rightarrow$ `Linear(128, 10)`
- **Training Setup:** 15 epochs, Adam optimizer (`lr=1e-3`, `weight_decay=1e-4`), Cross-Entropy Loss.

---

# Slide 5: Task 2 — Training Curves & Confusion Matrix
- Smooth convergence over 15 epochs: best validation accuracy **96.52%** (Epoch 10), final **Test Accuracy: 96.64%** (Macro F1: `0.9663`) on 4,074 test clips.
- Compact footprint (**1.625 MB**, **422,506 parameters**) and **0.809 ms** single-clip CPU latency.

![Task 2 Training Curves](../outputs/figures/task2_cnn_training_curves.png)
![Task 2 Confusion Matrix](../outputs/figures/task2_cnn_confusion_matrix.png)
