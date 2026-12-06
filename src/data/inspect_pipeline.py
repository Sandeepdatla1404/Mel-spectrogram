"""Task 1: Audio Processing Pipeline inspection, stats, and visualization script."""

import argparse
from pathlib import Path
from typing import Dict, List

from configs.config import DATA_DIR, FIGURES_DIR, METRICS_DIR, TARGET_COMMANDS, AudioConfig
from src.data.dataset import SpeechCommands10Dataset
from src.data.transforms import MelSpectrogramExtractor, standardize_waveform
from src.train.trainer import save_json
from src.utils.plotting import plot_dataset_distribution, plot_waveforms_and_spectrograms


def run_task1(sample_words: tuple[str, ...] = ("yes", "stop", "go"), download: bool = True) -> Dict[str, object]:
    """Download Speech Commands v0.02, compute stats, and generate Task 1 plots."""
    audio_cfg = AudioConfig()
    mel_extractor = MelSpectrogramExtractor(audio_cfg)

    split_datasets = {
        split: SpeechCommands10Dataset(
            subset=split,
            root=DATA_DIR,
            commands=TARGET_COMMANDS,
            audio_cfg=audio_cfg,
            download=(download and split == "training"),
        )
        for split in ("training", "validation", "testing")
    }

    split_counts = {split: ds.class_counts() for split, ds in split_datasets.items()}
    split_totals = {split: len(ds) for split, ds in split_datasets.items()}

    # Collect one sample per requested command word from the training split
    train_ds = split_datasets["training"]
    target_set = set(sample_words)
    collected: Dict[str, Dict[str, object]] = {}

    for fp in train_ds.filepaths:
        label = Path(fp).parent.name
        if label in target_set and label not in collected:
            wf, sr, _ = train_ds._load_audio(fp)
            std_wf = standardize_waveform(wf, sr, audio_cfg.sample_rate, audio_cfg.num_samples)
            mel_db = mel_extractor.forward_unnormalized_db(std_wf)
            collected[label] = {
                "label": label,
                "orig_samples": int(wf.shape[-1]),
                "orig_sample_rate": int(sr),
                "sample_rate": audio_cfg.sample_rate,
                "waveform": std_wf.squeeze(0).numpy(),
                "mel_db": mel_db.squeeze(0).numpy(),
                "mel_shape": list(mel_db.shape),
            }
        if len(collected) == len(target_set):
            break

    ordered_samples: List[Dict[str, object]] = [collected[w] for w in sample_words if w in collected]
    plot_waveforms_and_spectrograms(
        ordered_samples,
        FIGURES_DIR / "task1_waveforms_spectrograms.png",
    )
    plot_dataset_distribution(
        split_counts,
        TARGET_COMMANDS,
        FIGURES_DIR / "task1_dataset_distribution.png",
    )

    summary = {
        "target_commands": list(TARGET_COMMANDS),
        "audio_config": {
            "sample_rate": audio_cfg.sample_rate,
            "num_samples": audio_cfg.num_samples,
            "n_fft": audio_cfg.n_fft,
            "hop_length": audio_cfg.hop_length,
            "n_mels": audio_cfg.n_mels,
            "mel_tensor_shape": [1, audio_cfg.n_mels, 101],
        },
        "split_totals": split_totals,
        "split_class_counts": split_counts,
        "inspected_samples": [
            {
                "label": s["label"],
                "orig_samples": s["orig_samples"],
                "orig_sample_rate": s["orig_sample_rate"],
                "mel_shape": s["mel_shape"],
            }
            for s in ordered_samples
        ],
    }
    save_json(summary, METRICS_DIR / "task1_pipeline_summary.json")
    print("Task 1 complete. Split totals:", split_totals)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 1: Audio Pipeline Inspection")
    parser.add_argument("--no-download", action="store_true", help="Skip downloading dataset")
    args = parser.parse_args()
    run_task1(download=not args.no_download)
