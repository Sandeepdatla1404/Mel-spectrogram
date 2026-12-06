---
title: "Presentation 3: Audio Augmentations & Wav2Vec 2.0 Baseline Benchmarking"
subtitle: "Principles of Machine Intelligence — Project 4 (Tasks 4 & 5)"
---

# Slide 1: Task 4 — Audio Augmentation Strategy
To prevent overfitting to studio-clean recordings and improve generalization in noisy environments, we evaluate **4 training regimes**:
1. **Baseline (No Aug):** Raw standardized waveforms $\rightarrow$ Mel-Spectrogram.
2. **SpecAugment:** Frequency masking (`F=8`) + Time masking (`T=15`) on Mel-Spectrograms.
3. **Noise + Time Shift:** Additive Gaussian background noise (`SNR 5–20 dB`) + random time shifts ($\pm 100\text{ ms}$).
4. **All Augmentations:** Wave-level Noise + Time Shift followed by SpecAugment.

---

# Slide 2: Task 4 — Clean vs. Noisy Test Generalization
- Evaluated identically across **Clean**, **20 dB**, **10 dB**, **5 dB**, and **0 dB** AWGN test sets (4,074 clips):
  - **Baseline (No Aug):** `94.04%` Clean $\rightarrow$ `75.21%` (5 dB) $\rightarrow$ `57.61%` (0 dB)
  - **Noise + TimeShift:** `90.92%` Clean $\rightarrow$ `87.60%` (5 dB) $\rightarrow$ **`81.30%` (0 dB, +23.69 pp!)**
  - **All Augmentations:** `88.93%` Clean $\rightarrow$ `85.59%` (5 dB) $\rightarrow$ `80.78%` (0 dB)

![Task 4 Augmentation Robustness](../outputs/figures/task4_augmentation_robustness.png)

---

# Slide 3: Task 5 — Custom 2D CNN vs. Pre-Trained Wav2Vec 2.0
- **Baseline:** Hugging Face `facebook/wav2vec2-base` frozen feature extractor + MLP head on identical 1,000-clip clean & 10 dB test splits.
- **Benchmark Results:**
  - **2D CNN (Baseline):** `422,506` params | `1.62 MB` | `0.877 ms/clip` | **`97.70%` Clean** | **`91.30%` (10 dB)**
  - **2D CNN (All Augs):** `422,506` params | `1.62 MB` | **`0.807 ms/clip`** | `89.90%` Clean | `87.60%` (10 dB)
  - **Wav2Vec 2.0 (Base + Head):** `94,471,434` params | `360.46 MB` | `26.295 ms/clip` | `83.90%` Clean | `46.60%` (10 dB)

![Task 5 Baseline Benchmark](../outputs/figures/task5_baseline_benchmark.png)

---

# Slide 4: Architectural Trade-Offs & Error Analysis
- **2D CNN (Mel-Spectrogram):**
  - **222.5× smaller** (`1.62 MB` vs. `360.46 MB`) and **~30× faster** per clip than Wav2Vec 2.0.
  - Ideal for real-time edge / microcontroller keyword spotting.
- **Wav2Vec 2.0 (1D Self-Supervised):**
  - Pre-trained on clean 960h LibriSpeech; without domain fine-tuning or noisy pre-training, frozen representations struggle on short commands under 10 dB AWGN.

![Wav2Vec 2.0 Confusion Matrix](../outputs/figures/task5_wav2vec2_confusion_matrix.png)
