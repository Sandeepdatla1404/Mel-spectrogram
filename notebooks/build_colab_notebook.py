"""Generate the Google Colab notebook (.ipynb) for Tasks 1-5."""

import json
from pathlib import Path


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def build_notebook() -> dict:
    cells = [
        md_cell(
            """# Project 4: Speech — Mel-Spectrogram Audio Classifier (Google Colab Edition)

**Course:** Principles of Machine Intelligence (MTech)  
**Dataset:** Speech Commands v0.02 (10 target commands: `yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`)  

This notebook runs the full **5-Task Workflow** end-to-end on Google Colab (T4 GPU recommended via `Runtime -> Change runtime type -> T4 GPU`):
1. **Task 1:** Audio Processing Pipeline (`torchaudio`, 16 kHz 1-sec standardization, Mel-Spectrograms, waveform + spectrogram visualizations)
2. **Task 2:** Custom 2D CNN Audio Classifier (`nn.Module`, 15 epochs, Adam + Cross-Entropy, accuracy/loss curves & confusion matrix)
3. **Task 3:** Wav2Vec 2.0 Reference Components Verification (1D Temporal Conv Encoder, Gumbel-Softmax VQ, Contrastive InfoNCE Loss)
4. **Task 4:** Audio Augmentation Experiments (SpecAugment, Additive Gaussian Noise, Random Time Shift evaluated on Clean vs. Noisy SNR test sets)
5. **Task 5:** Benchmark vs. Hugging Face `facebook/wav2vec2-base` (Accuracy, Inference Latency in ms, Model Footprint in MB)"""
        ),
        md_cell("## 0. Colab Environment Setup & Repository Clone"),
        code_cell(
            """import os, sys, subprocess
import torch

print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# Replace with your GitHub repository URL after pushing!
REPO_URL = "https://github.com/YOUR_USERNAME/mel-spectrogram-speech-classifier.git"
REPO_DIR = "/content/mel-spectrogram-speech-classifier"

if os.path.exists("configs/config.py"):
    print("Already inside project repository:", os.getcwd())
elif os.path.exists(REPO_DIR):
    os.chdir(REPO_DIR)
    print("Switched to existing repo:", os.getcwd())
else:
    print("Cloning repository (update REPO_URL if needed)...")
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=False)
    if os.path.exists(REPO_DIR):
        os.chdir(REPO_DIR)

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

# Install lightweight extras if missing in Colab
!pip install -q soundfile transformers seaborn scikit-learn tqdm"""
        ),
        md_cell("## 1. Task 1 — Audio Processing Pipeline & Visualizations"),
        code_cell(
            """from IPython.display import Image, display
from src.data.inspect_pipeline import run_task1

task1_summary = run_task1(sample_words=("yes", "stop", "go"), download=True)
print("Split Totals:", task1_summary["split_totals"])
print("Mel-Spectrogram Shape:", task1_summary["audio_config"]["mel_tensor_shape"])

display(Image("outputs/figures/task1_waveforms_spectrograms.png"))
display(Image("outputs/figures/task1_dataset_distribution.png"))"""
        ),
        md_cell("## 2. Task 2 — Custom 2D CNN Speech Command Classifier (15 Epochs)"),
        code_cell(
            """from src.train.run_task2_cnn import run_task2

task2_results = run_task2(epochs=15, batch_size=64, learning_rate=1e-3)
print(f"Test Accuracy: {task2_results['test_accuracy']*100:.2f}%")
print(f"Trainable Params: {task2_results['parameters']['trainable_params']:,}")
print(f"Model Footprint: {task2_results['model_size_mb']:.2f} MB")

display(Image("outputs/figures/task2_cnn_training_curves.png"))
display(Image("outputs/figures/task2_cnn_confusion_matrix.png"))"""
        ),
        md_cell("## 3. Task 3 — Wav2Vec 2.0 From-Scratch Component Verification"),
        code_cell(
            """import torch
from src.models.wav2vec2_components import (
    TemporalConvFeatureEncoder,
    GumbelVectorQuantizer,
    Wav2Vec2ContrastiveLoss,
)

raw_wave = torch.randn(4, 16_000)
encoder = TemporalConvFeatureEncoder()
latent = encoder(raw_wave)
print("1D Conv Feature Encoder output:", latent.shape)  # (4, 49, 512)

quantizer = GumbelVectorQuantizer(input_dim=512, num_groups=2, num_vars=320, codebook_dim=256)
quantized, div_loss = quantizer(latent, temperature=2.0)
print("Quantized output:", quantized.shape, "| Diversity loss:", round(div_loss.item(), 4))

proj = torch.nn.Linear(256, 512)
mask = torch.zeros(4, latent.size(1), dtype=torch.bool)
mask[:, 12:22] = True
contrastive_loss = Wav2Vec2ContrastiveLoss(temperature=0.1, num_negatives=40)(latent, proj(quantized), mask)
print("InfoNCE Contrastive loss:", round(contrastive_loss.item(), 4))"""
        ),
        md_cell("## 4. Task 4 — Audio Augmentation Experiments (Clean vs. Noisy Test Sets)"),
        code_cell(
            """import pandas as pd
from src.train.run_task4_augmentations import run_task4

task4_results = run_task4(epochs=15, batch_size=64)
df_task4 = pd.DataFrame(task4_results["snr_results"]).T * 100.0
display(df_task4.round(2))
display(Image("outputs/figures/task4_augmentation_robustness.png"))"""
        ),
        md_cell("## 5. Task 5 — Pre-Trained Wav2Vec 2.0 Baseline Benchmark"),
        code_cell(
            """from src.train.run_task5_baseline import run_task5

task5_results = run_task5(epochs=15, batch_size=32)
df_bench = pd.DataFrame(task5_results["benchmark_table"])
display(df_bench)

display(Image("outputs/figures/task5_baseline_benchmark.png"))
display(Image("outputs/figures/task5_wav2vec2_confusion_matrix.png"))"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent / "Mel_Spectrogram_Speech_Classifier_Colab.ipynb"
    out_path.write_text(json.dumps(build_notebook(), indent=2), encoding="utf-8")
    print(f"Generated {out_path}")
