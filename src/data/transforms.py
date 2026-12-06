"""Audio preprocessing, Mel-Spectrogram extraction, and Task 4 augmentations."""

from typing import Optional

import torch
import torch.nn as nn
import torchaudio.transforms as T

from configs.config import AudioConfig, AugmentationConfig


def standardize_waveform(
    waveform: torch.Tensor,
    orig_sample_rate: int,
    target_sample_rate: int = 16_000,
    target_num_samples: int = 16_000,
) -> torch.Tensor:
    """Resample (if needed), convert to mono, and zero-pad/crop to fixed length.

    Args:
        waveform: Tensor of shape (channels, num_samples) or (num_samples,).
        orig_sample_rate: Original audio sampling rate in Hz.
        target_sample_rate: Target sampling rate (default 16,000 Hz).
        target_num_samples: Target sample count for 1-second clip (default 16,000).

    Returns:
        Mono waveform tensor of shape (1, target_num_samples).
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if orig_sample_rate != target_sample_rate:
        resampler = T.Resample(orig_freq=orig_sample_rate, new_freq=target_sample_rate)
        waveform = resampler(waveform)

    num_samples = waveform.size(-1)
    if num_samples < target_num_samples:
        pad_amount = target_num_samples - num_samples
        waveform = torch.nn.functional.pad(waveform, (0, pad_amount), mode="constant", value=0.0)
    elif num_samples > target_num_samples:
        start = (num_samples - target_num_samples) // 2
        waveform = waveform[:, start : start + target_num_samples]

    return waveform


class AdditiveGaussianNoise(nn.Module):
    """Add zero-mean Gaussian background noise at a target SNR range (in dB)."""

    def __init__(
        self,
        snr_db_min: float = 5.0,
        snr_db_max: float = 20.0,
        p: float = 0.5,
    ) -> None:
        super().__init__()
        self.snr_db_min = snr_db_min
        self.snr_db_max = snr_db_max
        self.p = p

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return waveform
        snr_db = torch.empty(1).uniform_(self.snr_db_min, self.snr_db_max).item()
        return add_gaussian_noise_at_snr(waveform, snr_db)


def add_gaussian_noise_at_snr(waveform: torch.Tensor, snr_db: float) -> torch.Tensor:
    """Add white Gaussian noise to a waveform at an exact Signal-to-Noise Ratio (dB)."""
    signal_power = waveform.pow(2).mean().clamp(min=1e-10)
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_power = signal_power / snr_linear
    noise = torch.randn_like(waveform) * torch.sqrt(noise_power)
    return (waveform + noise).clamp(-1.0, 1.0)


class RandomTimeShift(nn.Module):
    """Randomly shift a 1D waveform along the time axis with zero-fill."""

    def __init__(
        self,
        max_shift_ms: float = 100.0,
        sample_rate: int = 16_000,
        p: float = 0.5,
    ) -> None:
        super().__init__()
        self.max_shift_samples = int(round(max_shift_ms * sample_rate / 1000.0))
        self.p = p

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p or self.max_shift_samples <= 0:
            return waveform
        shift = int(
            torch.randint(-self.max_shift_samples, self.max_shift_samples + 1, (1,)).item()
        )
        if shift == 0:
            return waveform
        shifted = torch.zeros_like(waveform)
        if shift > 0:
            shifted[..., shift:] = waveform[..., :-shift]
        else:
            shifted[..., :shift] = waveform[..., -shift:]
        return shifted


class SpecAugment(nn.Module):
    """Apply SpecAugment frequency and time masking on a Mel-Spectrogram tensor."""

    def __init__(
        self,
        freq_mask_param: int = 8,
        time_mask_param: int = 15,
        p: float = 0.7,
    ) -> None:
        super().__init__()
        self.freq_mask = T.FrequencyMasking(freq_mask_param=freq_mask_param)
        self.time_mask = T.TimeMasking(time_mask_param=time_mask_param)
        self.p = p

    def forward(self, mel_spec: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return mel_spec
        return self.time_mask(self.freq_mask(mel_spec))


class MelSpectrogramExtractor(nn.Module):
    """Convert standardized 16 kHz waveforms into normalized log-Mel-Spectrogram images."""

    def __init__(self, cfg: Optional[AudioConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or AudioConfig()
        self.mel_spec = T.MelSpectrogram(
            sample_rate=self.cfg.sample_rate,
            n_fft=self.cfg.n_fft,
            win_length=self.cfg.win_length,
            hop_length=self.cfg.hop_length,
            f_min=self.cfg.f_min,
            f_max=self.cfg.f_max,
            n_mels=self.cfg.n_mels,
            power=2.0,
        )
        self.to_db = T.AmplitudeToDB(stype="power", top_db=self.cfg.top_db)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Compute per-clip standardized log-Mel-Spectrogram of shape (..., n_mels, time)."""
        power_mel = self.mel_spec(waveform)
        log_mel = self.to_db(power_mel)
        # Per-utterance zero-mean unit-variance normalization for stable CNN convergence
        mean = log_mel.mean(dim=(-2, -1), keepdim=True)
        std = log_mel.std(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
        return (log_mel - mean) / std

    def forward_unnormalized_db(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return raw dB Mel-Spectrogram (useful for Task 1 visualization)."""
        return self.to_db(self.mel_spec(waveform))


def build_augmentation_modules(
    mode: str,
    audio_cfg: Optional[AudioConfig] = None,
    aug_cfg: Optional[AugmentationConfig] = None,
) -> tuple[Optional[nn.Module], Optional[nn.Module]]:
    """Create waveform-level and spectrogram-level augmentation modules for Task 4.

    Supported modes:
        - "none": No augmentations (baseline)
        - "specaugment": Frequency + Time masking only
        - "noise_shift": Additive Gaussian noise + Random time shift
        - "all": Noise + Time shift + SpecAugment
    """
    audio_cfg = audio_cfg or AudioConfig()
    aug_cfg = aug_cfg or AugmentationConfig()

    wave_augs = []
    spec_aug: Optional[nn.Module] = None

    if mode in {"noise_shift", "all"}:
        wave_augs.append(
            AdditiveGaussianNoise(
                snr_db_min=aug_cfg.noise_snr_db_min,
                snr_db_max=aug_cfg.noise_snr_db_max,
                p=aug_cfg.aug_prob,
            )
        )
        wave_augs.append(
            RandomTimeShift(
                max_shift_ms=aug_cfg.max_time_shift_ms,
                sample_rate=audio_cfg.sample_rate,
                p=aug_cfg.aug_prob,
            )
        )

    if mode in {"specaugment", "all"}:
        spec_aug = SpecAugment(
            freq_mask_param=aug_cfg.freq_mask_param,
            time_mask_param=aug_cfg.time_mask_param,
            p=aug_cfg.aug_prob,
        )

    wave_aug = nn.Sequential(*wave_augs) if wave_augs else None
    return wave_aug, spec_aug
