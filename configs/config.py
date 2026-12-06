"""Central configuration for the Mel-Spectrogram Speech Command Classifier project."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
METRICS_DIR = OUTPUT_DIR / "metrics"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
DOCS_ASSETS_DIR = PROJECT_ROOT / "docs" / "assets"

TARGET_COMMANDS: Tuple[str, ...] = (
    "yes",
    "no",
    "up",
    "down",
    "left",
    "right",
    "on",
    "off",
    "stop",
    "go",
)


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16_000
    clip_duration_sec: float = 1.0
    num_samples: int = 16_000
    n_fft: int = 400          # 25 ms window at 16 kHz
    win_length: int = 400
    hop_length: int = 160     # 10 ms stride -> 101 time frames for 16,000 samples
    n_mels: int = 64
    f_min: float = 20.0
    f_max: float = 7_600.0
    top_db: float = 80.0


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    batch_size: int = 64
    epochs: int = 15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 0      # Safe default on macOS MPS/spawn
    dropout: float = 0.25


@dataclass(frozen=True)
class AugmentationConfig:
    freq_mask_param: int = 8
    time_mask_param: int = 15
    noise_snr_db_min: float = 5.0
    noise_snr_db_max: float = 20.0
    max_time_shift_ms: float = 100.0
    aug_prob: float = 0.7


@dataclass(frozen=True)
class ProjectConfig:
    commands: Tuple[str, ...] = TARGET_COMMANDS
    audio: AudioConfig = field(default_factory=AudioConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    aug: AugmentationConfig = field(default_factory=AugmentationConfig)
    wav2vec2_model_name: str = "facebook/wav2vec2-base"
