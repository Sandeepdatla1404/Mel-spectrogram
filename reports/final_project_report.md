# Final Project Report — Project 4: Speech (Mel-Spectrogram Audio Classifier)

**Course:** Principles of Machine Intelligence (MTech)  
**Project Title:** Mel-Spectrogram Audio Classifier & Self-Supervised Speech Baseline Benchmark  
**Dataset:** Google Speech Commands v0.02 (10 Target Command Words)  
**Target Classes:** `yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`

---

## 1. Executive Summary

This project implements an end-to-end spoken command recognition system from raw 16 kHz audio waveforms through 2D Log-Mel Spectrogram feature extraction, custom PyTorch 2D Convolutional Neural Network classification, audio-specific noise-robustness ablations, and empirical benchmarking against Hugging Face's pre-trained self-supervised **Wav2Vec 2.0** (`facebook/wav2vec2-base`).

Key experimental findings observed from our runs:
- Our custom 4-block 2D CNN (`MelSpectrogramCNN`, **422,506 parameters**, **1.625 MB** storage footprint) achieves **96.64% Top-1 Test Accuracy** on the full 4,074-clip test set with **0.809 ms** single-clip inference latency on CPU.
- Without augmentation, 2D CNN accuracy degrades by **36.43 percentage points** under 0 dB Additive White Gaussian Noise (94.04% Clean $\rightarrow$ 57.61% at 0 dB SNR). Training with **Additive Gaussian Noise + Random Time Shift** boosts 0 dB SNR accuracy to **81.30%** (**+23.69 pp**).
- Compared to a frozen `facebook/wav2vec2-base` feature extractor (**94,471,434 total parameters**, **360.46 MB**, **26.30 ms/clip**), our task-trained 2D Mel-Spectrogram CNN is **222.5× smaller**, **~30× faster**, and achieves higher clean (**97.70%** vs. **83.90%**) and 10 dB noisy (**91.30%** vs. **46.60%**) accuracy on the 1,000-clip benchmark split.

---

## 2. Task 1: Audio Processing Pipeline

### 2.1 Dataset Standardization
Using `torchaudio.datasets.SPEECHCOMMANDS`, we extract the 10-class subset across official splits:
- **Training Split:** 30,769 clips (~2,948–3,228 per class)
- **Validation Split:** 3,703 clips (~350–406 per class)
- **Testing Split:** 4,074 clips (~396–425 per class)

Every audio file is converted to mono at **16,000 Hz** and standardized to exactly **16,000 samples (1.0 second)** via right zero-padding (for shorter clips, e.g., `"stop"` at 13,375 samples and `"go"` at 11,889 samples) or center-cropping (if longer).

### 2.2 Mel-Spectrogram Extraction
Standardized waveforms are transformed via `torchaudio.transforms.MelSpectrogram` and `AmplitudeToDB`:
- Window / FFT size: `n_fft = 400` (25 ms), `hop_length = 160` (10 ms stride) $\rightarrow$ **101 time frames**
- Mel filterbanks: `n_mels = 64` spanning `20 Hz` to `7,600 Hz`
- Scaling & normalization: `top_db = 80.0`, followed by per-clip zero-mean unit-variance standardization
- Output image tensor shape: **`(1, 64, 101)`**

![Task 1 Waveforms and Mel-Spectrograms](../outputs/figures/task1_waveforms_spectrograms.png)
![Task 1 Dataset Distribution](../outputs/figures/task1_dataset_distribution.png)

---

## 3. Task 2: Custom 2D CNN Implementation & Results

### 3.1 Architecture (`src/models/cnn_classifier.py`)
Built directly with `torch.nn.Module` (no high-level model wrappers), treating the `(1, 64, 101)` Log-Mel Spectrogram as a single-channel 2D image:
- **4 Convolutional Blocks:** `Conv2d(3×3, padding=1, bias=False) -> BatchNorm2d -> ReLU -> MaxPool2d(2×2) -> Dropout2d`
  - Channel progression: `1 -> 32 -> 64 -> 128 -> 256`
- **Classification Head:** `AdaptiveAvgPool2d((1, 1)) -> Flatten -> Dropout(0.25) -> Linear(256, 128) -> ReLU -> Dropout(0.25) -> Linear(128, 10)`
- **Total Trainable Parameters:** `422,506` (`1.625 MB`)

### 3.2 Training Dynamics & Test Performance (Full Dataset, 15 Epochs, Adam `lr=1e-3`)
- Epoch 1: Train Acc `48.57%`, Val Acc `75.43%`
- Epoch 5: Train Acc `90.76%`, Val Acc `95.03%`
- Epoch 10: Train Acc `94.36%`, Val Acc **`96.52%`** (best validation checkpoint)
- Epoch 15: Train Acc `95.77%`, Val Acc `96.27%`
- **Full Test Set (4,074 clips):** Loss = `0.10036`, **Top-1 Accuracy = `96.64%`**, Macro F1 = `0.9663`

| Command | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `yes` | 0.990 | 0.983 | 0.987 | 419 |
| `no` | 0.970 | 0.953 | 0.961 | 405 |
| `up` | 0.951 | 0.965 | 0.958 | 425 |
| `down` | 0.940 | 0.958 | 0.949 | 406 |
| `left` | 0.976 | 0.976 | 0.976 | 412 |
| `right` | 0.982 | 0.985 | 0.984 | 396 |
| `on` | 0.951 | 0.972 | 0.961 | 396 |
| `off` | 0.977 | 0.940 | 0.958 | 402 |
| `stop` | 0.988 | 0.988 | 0.988 | 411 |
| `go` | 0.940 | 0.943 | 0.942 | 402 |

![Task 2 Training Curves](../outputs/figures/task2_cnn_training_curves.png)
![Task 2 Confusion Matrix](../outputs/figures/task2_cnn_confusion_matrix.png)

---

## 4. Task 3: Wav2Vec 2.0 Architectural Breakdown (Summary)

Full theoretical breakdown and equations are documented in [`reports/task3_wav2vec2_architecture.md`](task3_wav2vec2_architecture.md), paired with unit-tested from-scratch PyTorch modules in [`src/models/wav2vec2_components.py`](../src/models/wav2vec2_components.py):
1. **1D Temporal Conv Feature Encoder:** 7 `Conv1d` blocks (`512` channels, total stride `320` = 20 ms hop, receptive field `400` = 25 ms at 16 kHz) convert `(B, 16000)` waveforms directly into `(B, 49, 512)` latent frames without spectrogram extraction.
2. **Gumbel-Softmax Product Quantization:** $G=2$ codebooks $\times$ $V=320$ entries select discrete target units $q_t$ via straight-through Gumbel-Softmax gradients, regularized by codebook perplexity diversity loss $\mathcal{L}_d$.
3. **Masked InfoNCE Contrastive Loss:** Predicts true quantized target $q_t$ over $K=100$ in-utterance distractors at masked Transformer span positions.

---

## 5. Task 4: Audio Augmentation Experiments (Clean vs. Noisy Test Sets)

All four regimes were trained identically for **15 epochs** (`batch_size=128`) on a stratified **10,000-clip** training split and evaluated on the **full 4,074-clip** testing split across Clean audio and deterministic Additive White Gaussian Noise (AWGN) at 20, 10, 5, and 0 dB SNR:

| Training Regime | Clean Test | 20 dB SNR | 10 dB SNR | 5 dB SNR | 0 dB SNR | Drop (Clean $\rightarrow$ 0 dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (No Aug)** | **94.04%** | 89.72% | 83.01% | 75.21% | 57.61% | -36.43 pp |
| **SpecAugment** | 91.46% | 87.46% | 78.13% | 69.34% | 53.93% | -37.53 pp |
| **Noise + TimeShift** | 90.92% | **91.09%** | **90.01%** | **87.60%** | **81.30%** | **-9.62 pp** |
| **All Augmentations** | 88.93% | 89.52% | 87.87% | 85.59% | 80.78% | **-8.15 pp** |

### Empirical Observations
- **SpecAugment alone** drops random frequency/time stripes on clean spectra, which helps prevent memorization of clean formants on full-scale runs, but does **not** prepare CNN filters for broadband elevated noise floors at 0–10 dB SNR.
- **Additive Gaussian Noise + Random Time Shift** directly exposes convolutional kernels to raised noise floors and temporal onset variations, improving 0 dB SNR accuracy from **57.61% $\rightarrow$ 81.30% (+23.69 pp)** with only a modest clean-test trade-off.

![Task 4 Augmentation Robustness](../outputs/figures/task4_augmentation_robustness.png)

---

## 6. Task 5: Pre-Trained Audio Baseline Benchmark (`Wav2Vec 2.0`)

We benchmarked our custom 2D CNN checkpoints against Hugging Face `facebook/wav2vec2-base` (frozen 1D CNN + 12-layer Transformer feature extractor paired with a trained 2-layer MLP head on 4,000 stratified training clips) on an identical **1,000-clip** stratified test split (Clean and 10 dB SNR) on CPU:

| Model | Total Params | Trainable Params | Size (MB) | Latency / Clip (ms) | Clean Acc (1k split) | 10 dB Noisy Acc (1k split) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom 2D CNN (Baseline)** | 422,506 | 422,506 | **1.62** | 0.877 | **97.70%** | **91.30%** |
| **Custom 2D CNN (All Augs)** | 422,506 | 422,506 | **1.62** | **0.807** | 89.90% | 87.60% |
| **Wav2Vec 2.0 (Base + Head)** | 94,471,434 | 99,722 | 360.46 | 26.295 | 83.90% | 46.60% |

### Error Analysis & 2D CNN vs. 1D Self-Supervised Trade-Offs
1. **Error Analysis (Top Misclassifications):**
   - In the 2D CNN confusion matrix (4,074 test clips), the most frequent errors occur between acoustically similar short words: `off` $\rightarrow$ `up` (13), `no` $\leftrightarrow$ `go` (10 / 8), `go` $\rightarrow$ `down` (10), and `off` $\rightarrow$ `on` (8). These share brief vowel nuclei or onset/coda similarities in the 64-bin spectrogram.
   - In the frozen Wav2Vec 2.0 baseline (1,000 test clips), `no` (72.9% recall, often confused with `go`) and `left` (77.5% recall, confused with `up` and `right`) suffered most, alongside severe sensitivity to 10 dB AWGN (`46.60%`).
2. **Why 2D Mel-CNN Excels on Isolated Keyword Spotting:**
   - **Inductive Bias:** Log-Mel spectrograms expose formant trajectories and fricative energy bands as sharp 2D spatial edges matched directly by lightweight `3×3` 2D convolutions.
   - **Domain & Noise Mismatch of Frozen Wav2Vec 2.0:** `wav2vec2-base` was pre-trained on clean 960h LibriSpeech continuous audiobooks. Without end-to-end fine-tuning or noisy pre-training, mean-pooling its frozen frame embeddings blurs short transient consonant cues under additive noise.
   - **Edge Deployment:** At **1.62 MB** and **<1 ms** CPU latency, the 2D CNN fits on mobile/IoT hardware where a **360.46 MB**, **26.30 ms** Transformer is ~222× heavier and ~30× slower.

![Task 5 Baseline Benchmark](../outputs/figures/task5_baseline_benchmark.png)
![Task 5 Wav2Vec 2.0 Confusion Matrix](../outputs/figures/task5_wav2vec2_confusion_matrix.png)
