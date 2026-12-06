"""Task 4: Audio Augmentation Experiments (Clean vs. Noisy Test Sets)."""

import argparse
from typing import Dict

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
from src.data.transforms import build_augmentation_modules
from src.models.cnn_classifier import MelSpectrogramCNN
from src.train.trainer import evaluate_snr_sweep, fit_classifier, get_device, save_json, set_seed
from src.utils.plotting import plot_augmentation_robustness


EXPERIMENTS = (
    ("Baseline (No Aug)", "none"),
    ("SpecAugment", "specaugment"),
    ("Noise + TimeShift", "noise_shift"),
    ("All Augmentations", "all"),
)


def run_task4(
    epochs: int = 15,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    reuse_task2_baseline: bool = True,
) -> Dict[str, object]:
    """Train 2D CNN across 4 augmentation regimes and benchmark Clean vs. Noisy SNR test sets."""
    cfg = ProjectConfig()
    device = get_device()
    print(f"[Task 4] Running augmentation experiments on device: {device}")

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

    print("[Task 4] Caching validation Mel-Spectrograms & training waveforms...")
    val_ds = CachedSpeechDataset(val_base, precompute_mel=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Cache standardized waveforms once so wave-level augmentations run in-memory
    cached_wave_train = CachedSpeechDataset(train_base, precompute_mel=False)
    cached_mel_train = CachedSpeechDataset(train_base, precompute_mel=True)

    snr_results: Dict[str, Dict[str, float]] = {}
    histories: Dict[str, Dict[str, list]] = {}

    for label, mode in EXPERIMENTS:
        task2_ckpt = CHECKPOINTS_DIR / "task2_cnn_best.pt"
        ckpt_path = CHECKPOINTS_DIR / f"task4_cnn_{mode}.pt"
        model = MelSpectrogramCNN(num_classes=len(TARGET_COMMANDS), dropout=cfg.train.dropout)

        if mode == "none" and reuse_task2_baseline and task2_ckpt.exists() and max_train_samples is None:
            print(f"\n=== [Task 4] Reusing Task 2 checkpoint for {label} ===")
            model.to(device)
            model.load_state_dict(torch.load(task2_ckpt, map_location=device, weights_only=True))
            torch.save(model.state_dict(), ckpt_path)
            histories[label] = {}
        else:
            print(f"\n=== [Task 4] Training variant: {label} (mode={mode}) ===")
            set_seed(cfg.train.seed)
            wave_aug, spec_aug = build_augmentation_modules(mode, cfg.audio, cfg.aug)

            if wave_aug is None:
                cached_mel_train.spec_aug = spec_aug
                train_ds = cached_mel_train
            else:
                cached_wave_train.wave_aug = wave_aug
                cached_wave_train.spec_aug = spec_aug
                train_ds = cached_wave_train

            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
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
            histories[label] = history

        sweep = evaluate_snr_sweep(
            model=model,
            device=device,
            batch_size=batch_size,
            audio_cfg=cfg.audio,
            snr_levels_db=(None, 20.0, 10.0, 5.0, 0.0),
            max_samples=max_eval_samples,
        )
        snr_results[label] = {
            k: v for k, v in sweep.items() if k in {"clean", "snr_20db", "snr_10db", "snr_5db", "snr_0db"}
        }
        print(f"[Task 4] {label} -> {snr_results[label]}")

    plot_augmentation_robustness(snr_results, FIGURES_DIR / "task4_augmentation_robustness.png")
    output = {"snr_results": snr_results, "histories": histories}
    save_json(output, METRICS_DIR / "task4_augmentation_results.json")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 4: Audio Augmentation Experiments")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--no-reuse-baseline", action="store_true")
    args = parser.parse_args()
    run_task4(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        reuse_task2_baseline=not args.no_reuse_baseline,
    )
