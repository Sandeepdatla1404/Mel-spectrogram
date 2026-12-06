"""Metrics, parameter counting, model storage footprint, and inference latency utilities."""

import io
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def model_size_mb(model: nn.Module) -> float:
    """Measure serialized PyTorch state_dict size in megabytes (MB)."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell() / (1024.0 * 1024.0)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def measure_inference_latency(
    model: nn.Module,
    sample_input: torch.Tensor,
    device: torch.device,
    warmup_runs: int = 10,
    timed_runs: int = 50,
) -> Dict[str, float]:
    """Measure single-batch and per-sample inference latency (ms)."""
    model.eval()
    model.to(device)
    x = sample_input.to(device)
    batch_size = x.size(0)

    for _ in range(warmup_runs):
        _ = model(x)
    _sync_device(device)

    latencies_ms: List[float] = []
    for _ in range(timed_runs):
        start = time.perf_counter()
        _ = model(x)
        _sync_device(device)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    mean_batch_ms = float(np.mean(latencies_ms))
    std_batch_ms = float(np.std(latencies_ms))
    return {
        "batch_size": batch_size,
        "mean_batch_latency_ms": round(mean_batch_ms, 3),
        "std_batch_latency_ms": round(std_batch_ms, 3),
        "per_sample_latency_ms": round(mean_batch_ms / batch_size, 3),
    }


def compute_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    class_names: Tuple[str, ...] | List[str],
) -> Dict[str, object]:
    """Compute overall accuracy, confusion matrix, and per-class classification report."""
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report = classification_report(
        y_true,
        y_pred,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": acc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
