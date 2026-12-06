# Mel-Spectrogram Speech Command Classifier (MTech PMI — Project 4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sandeepdatla1404/Mel-spectrogram/blob/main/notebooks/Mel_Spectrogram_Speech_Classifier_Colab.ipynb)
[![GitHub Pages Demo](https://img.shields.io/badge/Demo-GitHub.io-0284c7)](https://sandeepdatla1404.github.io/Mel-spectrogram/)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/Course-MTech%20PMI-blue)

End-to-end speech command recognition system processing raw 16 kHz audio into 2D Log-Mel Spectrograms, classifying 10 spoken command words with a custom PyTorch `nn.Module` 2D CNN, analyzing noise-robust audio augmentations (SpecAugment, AWGN, Time Shift), and benchmarking against self-supervised **Wav2Vec 2.0** (`facebook/wav2vec2-base`).

---

## Target Dataset & Classes
**Google Speech Commands v0.02** (10 target classes):
`yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`  
All waveforms are standardized to **16,000 Hz**, mono, and **1.0 second (16,000 samples)** via zero-padding or center-cropping, then converted into `(1, 64, 101)` Log-Mel Spectrograms (`n_fft=400`, `hop_length=160`, `n_mels=64`).

---

## Project Structure

```text
mel-spectrogram-speech-classifier/
├── configs/config.py                         # Central audio, training, and augmentation configs
├── notebooks/
│   ├── Mel_Spectrogram_Speech_Classifier_Colab.ipynb  # End-to-end Google Colab notebook (T4 GPU ready)
│   └── build_colab_notebook.py               # Notebook generator script
├── src/
│   ├── data/
│   │   ├── dataset.py                        # SpeechCommands10Dataset + CachedSpeechDataset
│   │   ├── transforms.py                     # MelSpectrogramExtractor + Task 4 augmentations
│   │   └── inspect_pipeline.py               # Task 1 script & plots
│   ├── models/
│   │   ├── cnn_classifier.py                 # Task 2 custom 4-block 2D CNN (nn.Module)
│   │   ├── wav2vec2_components.py            # Task 3 from-scratch 1D Conv, Gumbel VQ, InfoNCE loss
│   │   └── wav2vec2_baseline.py              # Task 5 HuggingFace Wav2Vec2-base classifier wrapper
│   ├── train/
│   │   ├── trainer.py                        # Training/eval loops & SNR sweep evaluator
│   │   ├── run_task2_cnn.py                  # Task 2: 15-epoch CNN training & confusion matrix
│   │   ├── run_task4_augmentations.py        # Task 4: Clean vs. Noisy SNR ablations
│   │   └── run_task5_baseline.py             # Task 5: CNN vs. Wav2Vec 2.0 benchmark
│   └── utils/
│       ├── metrics.py                        # Parameter count, MB footprint, ms latency, F1/CM
│       └── plotting.py                       # Publication-quality plots for Tasks 1–5
├── reports/
│   ├── task3_wav2vec2_architecture.md        # Task 3 architectural paper on Wav2Vec 2.0
│   └── final_project_report.md               # Complete MTech project report (Tasks 1–5)
├── presentations/                            # 3 course presentation decks (Tasks 1-2, 3, 4-5)
├── docs/                                     # GitHub Pages (github.io) interactive demo site
├── outputs/
│   ├── figures/                              # Generated PNG plots
│   └── metrics/                              # JSON experimental logs
├── scripts/run_all.py                        # End-to-end runner + docs asset sync
└── tests/test_pipeline_and_models.py         # Pytest unit tests
```

---

## Quick Start

### Option A: Run in Google Colab (Recommended for GPU)
1. Click the **Open in Colab** badge above (or upload `notebooks/Mel_Spectrogram_Speech_Classifier_Colab.ipynb` to [Google Colab](https://colab.research.google.com)).
2. Select `Runtime -> Change runtime type -> T4 GPU`.
3. Update `REPO_URL` in Cell 1 to your GitHub URL and run all cells (`Runtime -> Run all`).

### Option B: Run Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests
PYTHONPATH=. pytest -v

# Run full 5-task pipeline
PYTHONPATH=. python scripts/run_all.py --epochs 15
```

---

## Observed Experimental Results

### Task 2: Custom 2D CNN (Full Speech Commands 10-Class Split, 15 Epochs)
- **Test Accuracy (4,074 clips):** **96.64%** (Macro F1: `0.9663`)
- **Parameters / Footprint:** `422,506` params (`1.625 MB`)
- **Inference Latency:** `0.809 ms` per 1-second clip (CPU)

### Task 4: Audio Augmentation Robustness (10k Train / 4,074 Test)
| Regime | Clean | 20 dB SNR | 10 dB SNR | 5 dB SNR | 0 dB SNR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (No Aug) | **94.04%** | 89.72% | 83.01% | 75.21% | 57.61% |
| SpecAugment | 91.46% | 87.46% | 78.13% | 69.34% | 53.93% |
| Noise + TimeShift | 90.92% | **91.09%** | **90.01%** | **87.60%** | **81.30%** |
| All Augmentations | 88.93% | 89.52% | 87.87% | 85.59% | 80.78% |

### Task 5: Custom 2D CNN vs. Pre-Trained Wav2Vec 2.0 (1,000-Clip Test Split)
| Model | Params | Size (MB) | Latency / Clip | Clean Acc | 10 dB Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Custom 2D CNN (Baseline) | 422,506 | **1.62** | 0.877 ms | **97.70%** | **91.30%** |
| Custom 2D CNN (All Augs) | 422,506 | **1.62** | **0.807 ms** | 89.90% | 87.60% |
| Wav2Vec 2.0 (Base + Head) | 94,471,434 | 360.46 | 26.295 ms | 83.90% | 46.60% |

---

## Deliverables Mapping
- **Task 1 (Audio Pipeline):** `src/data/transforms.py`, `src/data/inspect_pipeline.py`, `outputs/figures/task1_*.png`
- **Task 2 (Custom 2D CNN):** `src/models/cnn_classifier.py`, `src/train/run_task2_cnn.py`, `outputs/figures/task2_*.png`
- **Task 3 (Wav2Vec 2.0 Theory + Code):** `reports/task3_wav2vec2_architecture.md`, `src/models/wav2vec2_components.py`
- **Task 4 (Audio Augmentations):** `src/train/run_task4_augmentations.py`, `outputs/figures/task4_augmentation_robustness.png`
- **Task 5 (Pre-Trained Baseline Benchmark):** `src/train/run_task5_baseline.py`, `outputs/figures/task5_*.png`
- **GitHub.io Interactive Demo:** `docs/index.html` (enable GitHub Pages from `main` branch `/docs` folder)
- **Presentations & Final Report:** `presentations/` and `reports/final_project_report.md`
