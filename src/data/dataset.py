"""Speech Commands v0.02 10-class dataset wrapper using torchaudio."""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import soundfile as sf
import torch
from torch.utils.data import Dataset
from torchaudio.datasets import SPEECHCOMMANDS

from configs.config import DATA_DIR, TARGET_COMMANDS, AudioConfig
from src.data.transforms import (
    MelSpectrogramExtractor,
    add_gaussian_noise_at_snr,
    standardize_waveform,
)


class SubsetSC(SPEECHCOMMANDS):
    """Official Speech Commands v0.02 split loader filtered to target command words."""

    def __init__(
        self,
        root: Path = DATA_DIR,
        subset: str = "training",
        commands: Tuple[str, ...] = TARGET_COMMANDS,
        download: bool = True,
    ) -> None:
        root.mkdir(parents=True, exist_ok=True)
        super().__init__(str(root), download=download, subset=subset)
        self.commands = set(commands)
        self._walker = [
            filepath
            for filepath in self._walker
            if Path(filepath).parent.name in self.commands
        ]


class SpeechCommands10Dataset(Dataset):
    """10-class Speech Commands dataset returning Mel-Spectrograms or raw waveforms.

    Supports deterministic noisy test evaluation (via `eval_snr_db`) and optional
    waveform/spectrogram augmentations for Task 4.
    """

    def __init__(
        self,
        subset: str = "training",
        root: Path = DATA_DIR,
        commands: Tuple[str, ...] = TARGET_COMMANDS,
        audio_cfg: Optional[AudioConfig] = None,
        return_mode: str = "mel",
        wave_aug: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        spec_aug: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        eval_snr_db: Optional[float] = None,
        download: bool = True,
        max_samples: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.commands = tuple(commands)
        self.label_to_idx: Dict[str, int] = {cmd: i for i, cmd in enumerate(self.commands)}
        self.idx_to_label: Dict[int, str] = {i: cmd for i, cmd in enumerate(self.commands)}
        self.audio_cfg = audio_cfg or AudioConfig()
        self.return_mode = return_mode
        self.wave_aug = wave_aug
        self.spec_aug = spec_aug
        self.eval_snr_db = eval_snr_db

        self.sc = SubsetSC(root=root, subset=subset, commands=self.commands, download=download)
        self.filepaths: List[str] = list(self.sc._walker)
        if max_samples is not None and max_samples < len(self.filepaths):
            import random
            rng = random.Random(42)
            rng.shuffle(self.filepaths)
            self.filepaths = self.filepaths[:max_samples]

        self.mel_extractor = MelSpectrogramExtractor(self.audio_cfg)

    def __len__(self) -> int:
        return len(self.filepaths)

    def _load_audio(self, filepath: str) -> Tuple[torch.Tensor, int, str]:
        data, sample_rate = sf.read(filepath, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T)  # (channels, num_samples)
        label = Path(filepath).parent.name
        return waveform, int(sample_rate), label

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        filepath = self.filepaths[idx]
        waveform, sample_rate, label = self._load_audio(filepath)
        waveform = standardize_waveform(
            waveform,
            orig_sample_rate=sample_rate,
            target_sample_rate=self.audio_cfg.sample_rate,
            target_num_samples=self.audio_cfg.num_samples,
        )

        if self.eval_snr_db is not None:
            # Deterministic per-sample noise generator for reproducible noisy evaluation
            gen = torch.Generator().manual_seed(10_000 + idx)
            signal_power = waveform.pow(2).mean().clamp(min=1e-10)
            noise_power = signal_power / (10.0 ** (self.eval_snr_db / 10.0))
            noise = torch.randn(waveform.shape, generator=gen, dtype=waveform.dtype) * torch.sqrt(
                noise_power
            )
            waveform = (waveform + noise).clamp(-1.0, 1.0)
        elif self.wave_aug is not None:
            waveform = self.wave_aug(waveform)

        target = self.label_to_idx[label]
        if self.return_mode == "waveform":
            return waveform.squeeze(0), target

        mel_spec = self.mel_extractor(waveform)  # (1, n_mels, time_frames)
        if self.spec_aug is not None:
            mel_spec = self.spec_aug(mel_spec)

        return mel_spec, target

    def class_counts(self) -> Dict[str, int]:
        counts = {cmd: 0 for cmd in self.commands}
        for fp in self.filepaths:
            counts[Path(fp).parent.name] += 1
        return counts


class CachedSpeechDataset(Dataset):
    """In-memory cached waveform dataset for fast multi-epoch CNN training and Task 4 ablations."""

    def __init__(
        self,
        base_dataset: SpeechCommands10Dataset,
        wave_aug: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        spec_aug: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        precompute_mel: bool = False,
    ) -> None:
        super().__init__()
        self.wave_aug = wave_aug
        self.spec_aug = spec_aug
        self.precompute_mel = precompute_mel
        self.mel_extractor = base_dataset.mel_extractor
        self.commands = base_dataset.commands

        n = len(base_dataset)
        self.targets = torch.empty(n, dtype=torch.long)

        if precompute_mel:
            sample_mel, _ = base_dataset[0]
            self.data = torch.empty((n, *sample_mel.shape), dtype=torch.float32)
            for idx in range(n):
                fp = base_dataset.filepaths[idx]
                wf, sr, label = base_dataset._load_audio(fp)
                wf = standardize_waveform(
                    wf,
                    sr,
                    base_dataset.audio_cfg.sample_rate,
                    base_dataset.audio_cfg.num_samples,
                )
                self.data[idx] = self.mel_extractor(wf)
                self.targets[idx] = base_dataset.label_to_idx[label]
        else:
            # Store standardized waveforms in float16 (~1 GB for 30k 1s clips)
            self.data = torch.empty((n, 1, base_dataset.audio_cfg.num_samples), dtype=torch.float16)
            for idx in range(n):
                fp = base_dataset.filepaths[idx]
                wf, sr, label = base_dataset._load_audio(fp)
                wf = standardize_waveform(
                    wf,
                    sr,
                    base_dataset.audio_cfg.sample_rate,
                    base_dataset.audio_cfg.num_samples,
                )
                self.data[idx] = wf.half()
                self.targets[idx] = base_dataset.label_to_idx[label]

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        target = int(self.targets[idx].item())
        if self.precompute_mel:
            mel = self.data[idx].clone()
        else:
            wf = self.data[idx].float()
            if self.wave_aug is not None:
                wf = self.wave_aug(wf)
            mel = self.mel_extractor(wf)

        if self.spec_aug is not None:
            mel = self.spec_aug(mel)
        return mel, target
