"""Reusable PyTorch training, evaluation, and noisy-sweep routines."""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.config import DATA_DIR, TARGET_COMMANDS, AudioConfig
from src.data.dataset import SpeechCommands10Dataset
from src.utils.metrics import compute_classification_metrics


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select the fastest available accelerator: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Train model for one epoch and return (avg_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in tqdm(loader, desc="Train", leave=False):
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += batch_size

    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    """Evaluate model and return (avg_loss, accuracy, y_true, y_pred)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    for x, y in tqdm(loader, desc="Eval", leave=False):
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        preds = logits.argmax(dim=1)
        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        correct += (preds == y).sum().item()
        total += batch_size
        y_true.extend(y.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    return total_loss / max(total, 1), correct / max(total, 1), y_true, y_pred


def fit_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
    checkpoint_path: Path,
) -> Dict[str, List[float]]:
    """Train a classifier for `epochs` using Adam + CrossEntropyLoss and save best checkpoint."""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc, _, _ = evaluate_model(model, val_loader, criterion, device)

        history["train_loss"].append(round(tr_loss, 5))
        history["train_acc"].append(round(tr_acc, 5))
        history["val_loss"].append(round(va_loss, 5))
        history["val_acc"].append(round(va_acc, 5))

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc * 100:.2f}% | "
            f"Val Loss: {va_loss:.4f} Acc: {va_acc * 100:.2f}%"
        )

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), checkpoint_path)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    return history


def evaluate_snr_sweep(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    audio_cfg: Optional[AudioConfig] = None,
    snr_levels_db: Tuple[Optional[float], ...] = (None, 20.0, 10.0, 5.0, 0.0),
    max_samples: Optional[int] = None,
    return_mode: str = "mel",
) -> Dict[str, float]:
    """Evaluate a trained model across clean and noisy test sets."""
    criterion = nn.CrossEntropyLoss()
    results: Dict[str, float] = {}

    for snr in snr_levels_db:
        key = "clean" if snr is None else f"snr_{int(snr)}db"
        ds = SpeechCommands10Dataset(
            subset="testing",
            root=DATA_DIR,
            commands=TARGET_COMMANDS,
            audio_cfg=audio_cfg,
            return_mode=return_mode,
            eval_snr_db=snr,
            download=False,
            max_samples=max_samples,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        _, acc, y_true, y_pred = evaluate_model(model, loader, criterion, device)
        results[key] = round(acc, 5)
        if snr is None:
            metrics = compute_classification_metrics(y_true, y_pred, TARGET_COMMANDS)
            results["clean_confusion_matrix"] = metrics["confusion_matrix"]  # type: ignore[assignment]
            results["clean_report"] = metrics["classification_report"]        # type: ignore[assignment]

    return results


def save_json(payload: object, path: Path) -> None:
    """Write formatted JSON output to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
