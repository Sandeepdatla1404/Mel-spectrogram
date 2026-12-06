"""Task 5: Benchmark Custom 2D CNN vs. Pre-Trained HuggingFace Wav2Vec 2.0 Baseline."""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from configs.config import (
    CHECKPOINTS_DIR,
    DATA_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    TARGET_COMMANDS,
    ProjectConfig,
)
from src.data.dataset import SpeechCommands10Dataset
from src.models.cnn_classifier import MelSpectrogramCNN
from src.models.wav2vec2_baseline import Wav2Vec2LinearProbe, Wav2Vec2SpeechClassifier
from src.train.trainer import (
    evaluate_model,
    evaluate_snr_sweep,
    fit_classifier,
    get_device,
    save_json,
    set_seed,
)
from src.utils.metrics import (
    compute_classification_metrics,
    count_parameters,
    measure_inference_latency,
    model_size_mb,
)
from src.utils.plotting import plot_baseline_benchmark, plot_confusion_matrix


@torch.no_grad()
def extract_wav2vec2_embeddings(
    backbone_wrapper: Wav2Vec2SpeechClassifier,
    dataset: SpeechCommands10Dataset,
    batch_size: int,
    device: torch.device,
    desc: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract and cache mean-pooled Wav2Vec 2.0 embeddings for fast head training."""
    backbone_wrapper.eval()
    backbone_wrapper.to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_embs: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []

    for waveforms, targets in tqdm(loader, desc=desc):
        waveforms = waveforms.to(device)
        embs = backbone_wrapper.extract_embeddings(waveforms)
        all_embs.append(embs.cpu())
        all_targets.append(targets)

    return torch.cat(all_embs, dim=0), torch.cat(all_targets, dim=0)


def run_task5(
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
) -> Dict[str, object]:
    """Compare custom 2D CNN (clean & augmented) against Wav2Vec 2.0 baseline."""
    cfg = ProjectConfig()
    set_seed(cfg.train.seed)
    device = get_device()
    print(f"[Task 5] Running Wav2Vec 2.0 benchmark on device: {device}")

    train_wave_ds = SpeechCommands10Dataset(
        subset="training",
        root=DATA_DIR,
        commands=TARGET_COMMANDS,
        audio_cfg=cfg.audio,
        return_mode="waveform",
        download=False,
        max_samples=max_train_samples,
    )
    val_wave_ds = SpeechCommands10Dataset(
        subset="validation",
        root=DATA_DIR,
        commands=TARGET_COMMANDS,
        audio_cfg=cfg.audio,
        return_mode="waveform",
        download=False,
        max_samples=max_eval_samples,
    )
    test_wave_ds = SpeechCommands10Dataset(
        subset="testing",
        root=DATA_DIR,
        commands=TARGET_COMMANDS,
        audio_cfg=cfg.audio,
        return_mode="waveform",
        download=False,
        max_samples=max_eval_samples,
    )
    noisy_test_wave_ds = SpeechCommands10Dataset(
        subset="testing",
        root=DATA_DIR,
        commands=TARGET_COMMANDS,
        audio_cfg=cfg.audio,
        return_mode="waveform",
        eval_snr_db=10.0,
        download=False,
        max_samples=max_eval_samples,
    )

    w2v_model = Wav2Vec2SpeechClassifier(
        model_name=cfg.wav2vec2_model_name,
        num_classes=len(TARGET_COMMANDS),
        freeze_encoder=True,
    )

    tr_x, tr_y = extract_wav2vec2_embeddings(
        w2v_model, train_wave_ds, batch_size=batch_size, device=device, desc="Wav2Vec2 Train"
    )
    va_x, va_y = extract_wav2vec2_embeddings(
        w2v_model, val_wave_ds, batch_size=batch_size, device=device, desc="Wav2Vec2 Val"
    )
    te_x, te_y = extract_wav2vec2_embeddings(
        w2v_model, test_wave_ds, batch_size=batch_size, device=device, desc="Wav2Vec2 Test Clean"
    )
    no_x, no_y = extract_wav2vec2_embeddings(
        w2v_model, noisy_test_wave_ds, batch_size=batch_size, device=device, desc="Wav2Vec2 Test 10dB"
    )

    probe = Wav2Vec2LinearProbe(hidden_size=tr_x.size(1), num_classes=len(TARGET_COMMANDS))
    probe_ckpt = CHECKPOINTS_DIR / "task5_wav2vec2_probe.pt"
    fit_classifier(
        model=probe,
        train_loader=DataLoader(TensorDataset(tr_x, tr_y), batch_size=128, shuffle=True),
        val_loader=DataLoader(TensorDataset(va_x, va_y), batch_size=128, shuffle=False),
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=1e-4,
        device=device,
        checkpoint_path=probe_ckpt,
    )

    # Sync trained head weights into full Wav2Vec2SpeechClassifier for end-to-end latency & footprint
    w2v_model.classifier.load_state_dict(probe.head.state_dict())
    criterion = torch.nn.CrossEntropyLoss()

    _, w2v_clean_acc, y_true, y_pred = evaluate_model(
        probe, DataLoader(TensorDataset(te_x, te_y), batch_size=128), criterion, device
    )
    _, w2v_10db_acc, _, _ = evaluate_model(
        probe, DataLoader(TensorDataset(no_x, no_y), batch_size=128), criterion, device
    )

    w2v_metrics = compute_classification_metrics(y_true, y_pred, TARGET_COMMANDS)
    plot_confusion_matrix(
        np.array(w2v_metrics["confusion_matrix"]),
        TARGET_COMMANDS,
        title=f"Wav2Vec 2.0 Baseline Confusion Matrix (Test Acc: {w2v_clean_acc * 100:.2f}%)",
        save_path=FIGURES_DIR / "task5_wav2vec2_confusion_matrix.png",
    )

    # Measure full end-to-end Wav2Vec2 latency & footprint
    sample_wave = torch.randn(1, cfg.audio.num_samples)
    w2v_latency = measure_inference_latency(w2v_model, sample_wave, device, warmup_runs=5, timed_runs=25)
    w2v_params = count_parameters(w2v_model)
    w2v_size_mb = round(model_size_mb(w2v_model), 2)

    # Compare against saved Task 2 / Task 4 custom 2D CNN checkpoints
    benchmark_rows: List[Dict[str, object]] = []
    cnn_candidates = [
        ("Custom 2D CNN (Baseline)", CHECKPOINTS_DIR / "task2_cnn_best.pt"),
        ("Custom 2D CNN (All Augs)", CHECKPOINTS_DIR / "task4_cnn_all.pt"),
    ]
    sample_mel = torch.randn(1, 1, cfg.audio.n_mels, 101)

    for name, ckpt in cnn_candidates:
        if ckpt.exists():
            cnn = MelSpectrogramCNN(num_classes=len(TARGET_COMMANDS), dropout=cfg.train.dropout)
            cnn.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            sweep = evaluate_snr_sweep(
                cnn,
                device=device,
                batch_size=64,
                audio_cfg=cfg.audio,
                snr_levels_db=(None, 10.0),
                max_samples=max_eval_samples,
            )
            lat = measure_inference_latency(cnn, sample_mel, device, warmup_runs=10, timed_runs=50)
            params = count_parameters(cnn)
            benchmark_rows.append(
                {
                    "model": name,
                    "total_params": params["total_params"],
                    "trainable_params": params["trainable_params"],
                    "model_size_mb": round(model_size_mb(cnn), 2),
                    "per_sample_latency_ms": lat["per_sample_latency_ms"],
                    "clean_acc": sweep["clean"],
                    "noisy_10db_acc": sweep["snr_10db"],
                }
            )

    benchmark_rows.append(
        {
            "model": "Wav2Vec 2.0 (Base + Head)",
            "total_params": w2v_params["total_params"],
            "trainable_params": w2v_params["trainable_params"],
            "model_size_mb": w2v_size_mb,
            "per_sample_latency_ms": w2v_latency["per_sample_latency_ms"],
            "clean_acc": round(w2v_clean_acc, 5),
            "noisy_10db_acc": round(w2v_10db_acc, 5),
        }
    )

    plot_baseline_benchmark(benchmark_rows, FIGURES_DIR / "task5_baseline_benchmark.png")
    results = {
        "device": str(device),
        "benchmark_table": benchmark_rows,
        "wav2vec2_classification_report": w2v_metrics["classification_report"],
        "wav2vec2_confusion_matrix": w2v_metrics["confusion_matrix"],
    }
    save_json(results, METRICS_DIR / "task5_baseline_benchmark.json")
    print("[Task 5] Benchmark complete:")
    for row in benchmark_rows:
        print(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 5: Wav2Vec 2.0 Baseline Benchmark")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    args = parser.parse_args()
    run_task5(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )
