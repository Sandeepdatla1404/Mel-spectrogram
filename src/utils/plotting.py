"""Publication-quality Matplotlib/Seaborn plots for Tasks 1, 2, 4, and 5."""

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def plot_waveforms_and_spectrograms(
    samples: List[Dict[str, object]],
    save_path: Path,
) -> None:
    """Plot Task 1 waveform (top row) and dB Mel-Spectrogram (bottom row) for 3 words."""
    n = len(samples)
    fig, axes = plt.subplots(2, n, figsize=(5.2 * n, 6.8), constrained_layout=True)
    if n == 1:
        axes = axes[:, np.newaxis]

    for col, item in enumerate(samples):
        label = str(item["label"])
        waveform = np.asarray(item["waveform"])
        mel_db = np.asarray(item["mel_db"])
        sr = int(item["sample_rate"])
        duration = len(waveform) / sr
        t = np.linspace(0.0, duration, num=len(waveform))

        ax_wave = axes[0, col]
        ax_wave.plot(t, waveform, color="#2563eb", linewidth=0.8)
        ax_wave.set_title(f'Command: "{label}" — Time-Domain Waveform', fontweight="bold")
        ax_wave.set_xlabel("Time (s)")
        ax_wave.set_ylabel("Amplitude")
        ax_wave.set_ylim(-1.05, 1.05)

        ax_mel = axes[1, col]
        img = ax_mel.imshow(
            mel_db,
            origin="lower",
            aspect="auto",
            cmap="magma",
            extent=[0.0, duration, 0, mel_db.shape[0]],
        )
        ax_mel.set_title(f'Command: "{label}" — Log-Mel Spectrogram', fontweight="bold")
        ax_mel.set_xlabel("Time (s)")
        ax_mel.set_ylabel("Mel Filterbank Bin")
        fig.colorbar(img, ax=ax_mel, format="%+2.0f dB", fraction=0.046, pad=0.04)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_distribution(
    split_counts: Dict[str, Dict[str, int]],
    commands: Sequence[str],
    save_path: Path,
) -> None:
    """Plot stacked or grouped class counts across train/val/test splits."""
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    x = np.arange(len(commands))
    width = 0.26
    colors = {"training": "#2563eb", "validation": "#16a34a", "testing": "#f59e0b"}

    for idx, (split_name, counts) in enumerate(split_counts.items()):
        vals = [counts.get(cmd, 0) for cmd in commands]
        ax.bar(
            x + (idx - 1) * width,
            vals,
            width=width,
            label=split_name.capitalize(),
            color=colors.get(split_name, "#64748b"),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(commands, fontsize=11)
    ax.set_ylabel("Number of 1-sec Clips")
    ax.set_title("Speech Commands v0.02 (10-Class Subset) Split Distribution", fontweight="bold")
    max_val = max((max(c.values(), default=0) for c in split_counts.values()), default=100)
    ax.set_ylim(0, max_val * 1.18)
    ax.legend(ncol=3, loc="upper right")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    history: Dict[str, List[float]],
    title_prefix: str,
    save_path: Path,
) -> None:
    """Plot Task 2 training & validation loss and accuracy curves."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)

    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="#2563eb")
    ax1.plot(epochs, history["val_loss"], marker="s", label="Validation Loss", color="#dc2626")
    ax1.set_title(f"{title_prefix}: Cross-Entropy Loss", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(
        epochs,
        [a * 100.0 for a in history["train_acc"]],
        marker="o",
        label="Train Accuracy",
        color="#2563eb",
    )
    ax2.plot(
        epochs,
        [a * 100.0 for a in history["val_acc"]],
        marker="s",
        label="Validation Accuracy",
        color="#16a34a",
    )
    ax2.set_title(f"{title_prefix}: Classification Accuracy", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 102)
    ax2.legend()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    title: str,
    save_path: Path,
) -> None:
    """Plot normalized/annotated confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(9, 7.5), constrained_layout=True)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Command", fontsize=11)
    ax.set_ylabel("True Command", fontsize=11)
    ax.set_title(title, fontweight="bold")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_augmentation_robustness(
    results: Dict[str, Dict[str, float]],
    save_path: Path,
) -> None:
    """Plot Task 4 Clean vs Noisy SNR accuracy comparison across augmentation strategies."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), constrained_layout=True)

    snr_keys = ["clean", "snr_20db", "snr_10db", "snr_5db", "snr_0db"]
    snr_labels = ["Clean", "20 dB", "10 dB", "5 dB", "0 dB"]
    palette = ["#64748b", "#2563eb", "#f59e0b", "#16a34a"]

    for idx, (variant, metrics_dict) in enumerate(results.items()):
        accs = [metrics_dict.get(k, 0.0) * 100.0 for k in snr_keys]
        ax1.plot(
            snr_labels,
            accs,
            marker="o",
            linewidth=2.2,
            label=variant,
            color=palette[idx % len(palette)],
        )

    ax1.set_title("Noise Robustness Curve (Clean vs. AWGN Test Sets)", fontweight="bold")
    ax1.set_xlabel("Test Condition (Signal-to-Noise Ratio)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_ylim(0, 102)
    ax1.legend()

    variants = list(results.keys())
    clean_vals = [results[v]["clean"] * 100.0 for v in variants]
    noisy10_vals = [results[v]["snr_10db"] * 100.0 for v in variants]
    noisy5_vals = [results[v]["snr_5db"] * 100.0 for v in variants]

    x = np.arange(len(variants))
    w = 0.25
    ax2.bar(x - w, clean_vals, width=w, label="Clean Test", color="#2563eb")
    ax2.bar(x, noisy10_vals, width=w, label="Noisy (10 dB SNR)", color="#f59e0b")
    ax2.bar(x + w, noisy5_vals, width=w, label="Noisy (5 dB SNR)", color="#dc2626")
    ax2.set_xticks(x)
    ax2.set_xticklabels(variants, rotation=15, ha="right")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_ylim(0, 116)
    ax2.set_title("Task 4: Clean vs. Noisy Test Accuracy by Augmentation", fontweight="bold")
    ax2.legend(ncol=3, loc="upper center")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_baseline_benchmark(
    benchmark_rows: List[Dict[str, object]],
    save_path: Path,
) -> None:
    """Plot Task 5 comparison: Accuracy, Inference Latency (ms), and Model Size (MB)."""
    models = [str(r["model"]) for r in benchmark_rows]
    clean_acc = [float(r["clean_acc"]) * 100.0 for r in benchmark_rows]
    latency_ms = [float(r["per_sample_latency_ms"]) for r in benchmark_rows]
    size_mb = [float(r["model_size_mb"]) for r in benchmark_rows]
    colors = ["#2563eb", "#16a34a", "#9333ea"][: len(models)]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)

    bars0 = axes[0].bar(models, clean_acc, color=colors)
    axes[0].set_title("Clean Test Accuracy (%)", fontweight="bold")
    axes[0].set_ylim(0, 108)
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].bar_label(bars0, fmt="%.1f%%", padding=3)

    bars1 = axes[1].bar(models, latency_ms, color=colors)
    axes[1].set_title("Inference Latency (ms / clip)", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].bar_label(bars1, fmt="%.2f", padding=3)

    bars2 = axes[2].bar(models, size_mb, color=colors)
    axes[2].set_title("Model Storage Footprint (MB)", fontweight="bold")
    axes[2].tick_params(axis="x", rotation=12)
    axes[2].bar_label(bars2, fmt="%.2f", padding=3)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
