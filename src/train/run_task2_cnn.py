"""Task 2: Train and evaluate the custom 2D CNN Speech Command Classifier."""

import argparse
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from configs.config import (
    CHECKPOINTS_DIR,
    DATA_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    TARGET_COMMANDS,
    ProjectConfig,
)
from src.data.dataset import CachedSpeechDataset, SpeechCommands10Dataset
from src.models.cnn_classifier import MelSpectrogramCNN
from src.train.trainer import evaluate_model, fit_classifier, get_device, save_json, set_seed
from src.utils.metrics import (
    compute_classification_metrics,
    count_parameters,
    measure_inference_latency,
    model_size_mb,
)
from src.utils.plotting import plot_confusion_matrix, plot_training_curves


def run_task2(
    epochs: int = 15,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
) -> Dict[str, object]:
    """Train custom 2D CNN on Mel-Spectrograms for 15 epochs and export metrics & plots."""
    cfg = ProjectConfig()
    set_seed(cfg.train.seed)
    device = get_device()
    print(f"[Task 2] Running on device: {device}")

    train_base = SpeechCommands10Dataset(
        subset="training",
        root=DATA_DIR,
        commands=TARGET_COMMANDS,
        audio_cfg=cfg.audio,
        download=False,
        max_samples=max_train_samples,
    )
    val_base = SpeechCommands10Dataset(
        subset="validation",
        root=DATA_DIR,
        commands=TARGET_COMMANDS,
        audio_cfg=cfg.audio,
        download=False,
        max_samples=max_eval_samples,
    )
    test_base = SpeechCommands10Dataset(
        subset="testing",
        root=DATA_DIR,
        commands=TARGET_COMMANDS,
        audio_cfg=cfg.audio,
        download=False,
        max_samples=max_eval_samples,
    )

    print("[Task 2] Caching Mel-Spectrogram tensors in memory for fast training...")
    train_ds = CachedSpeechDataset(train_base, precompute_mel=True)
    val_ds = CachedSpeechDataset(val_base, precompute_mel=True)
    test_ds = CachedSpeechDataset(test_base, precompute_mel=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = MelSpectrogramCNN(num_classes=len(TARGET_COMMANDS), dropout=cfg.train.dropout)
    ckpt_path = CHECKPOINTS_DIR / "task2_cnn_best.pt"

    history = fit_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=cfg.train.weight_decay,
        device=device,
        checkpoint_path=ckpt_path,
    )

    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc, y_true, y_pred = evaluate_model(model, test_loader, criterion, device)
    cls_metrics = compute_classification_metrics(y_true, y_pred, TARGET_COMMANDS)
    param_info = count_parameters(model)
    size_mb = round(model_size_mb(model), 3)

    sample_batch, _ = next(iter(test_loader))
    latency_batch = measure_inference_latency(model, sample_batch, device)
    latency_single = measure_inference_latency(model, sample_batch[:1], device)

    plot_training_curves(
        history,
        title_prefix="Custom 2D CNN (Mel-Spectrogram)",
        save_path=FIGURES_DIR / "task2_cnn_training_curves.png",
    )
    plot_confusion_matrix(
        np.array(cls_metrics["confusion_matrix"]),
        TARGET_COMMANDS,
        title=f"Custom 2D CNN Confusion Matrix (Test Acc: {test_acc * 100:.2f}%)",
        save_path=FIGURES_DIR / "task2_cnn_confusion_matrix.png",
    )

    results = {
        "device": str(device),
        "epochs": epochs,
        "parameters": param_info,
        "model_size_mb": size_mb,
        "history": history,
        "test_loss": round(test_loss, 5),
        "test_accuracy": round(test_acc, 5),
        "latency_batch": latency_batch,
        "latency_single": latency_single,
        "classification_report": cls_metrics["classification_report"],
        "confusion_matrix": cls_metrics["confusion_matrix"],
    }
    save_json(results, METRICS_DIR / "task2_cnn_results.json")
    print(f"[Task 2] Final Test Accuracy: {test_acc * 100:.2f}% | Size: {size_mb:.2f} MB")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 2: Custom 2D CNN Audio Classifier")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    run_task2(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)
