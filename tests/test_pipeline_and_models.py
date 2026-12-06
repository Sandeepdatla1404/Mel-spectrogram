"""Unit tests for Task 1-4 audio transforms, 2D CNN, and Task 3 Wav2Vec 2.0 components."""

import torch

from configs.config import AudioConfig
from src.data.transforms import (
    AdditiveGaussianNoise,
    MelSpectrogramExtractor,
    RandomTimeShift,
    SpecAugment,
    build_augmentation_modules,
    standardize_waveform,
)
from src.models.cnn_classifier import MelSpectrogramCNN
from src.models.wav2vec2_components import (
    GumbelVectorQuantizer,
    TemporalConvFeatureEncoder,
    Wav2Vec2ContrastiveLoss,
)


def test_standardize_waveform_padding_and_cropping() -> None:
    short_wf = torch.randn(1, 8000)
    padded = standardize_waveform(short_wf, orig_sample_rate=16_000, target_num_samples=16_000)
    assert padded.shape == (1, 16_000)
    assert torch.allclose(padded[:, 8000:], torch.zeros(1, 8000))

    stereo_long = torch.randn(2, 24_000)
    cropped = standardize_waveform(stereo_long, orig_sample_rate=16_000, target_num_samples=16_000)
    assert cropped.shape == (1, 16_000)


def test_mel_spectrogram_shape_and_normalization() -> None:
    cfg = AudioConfig()
    extractor = MelSpectrogramExtractor(cfg)
    wf = torch.randn(1, cfg.num_samples)
    mel = extractor(wf)
    assert mel.shape == (1, cfg.n_mels, 101)
    assert abs(mel.mean().item()) < 1e-4


def test_task4_augmentations_preserve_shapes() -> None:
    wf = torch.randn(1, 16_000)
    noisy = AdditiveGaussianNoise(p=1.0)(wf)
    shifted = RandomTimeShift(max_shift_ms=100.0, p=1.0)(wf)
    assert noisy.shape == (1, 16_000)
    assert shifted.shape == (1, 16_000)

    mel = torch.randn(1, 64, 101)
    masked = SpecAugment(p=1.0)(mel)
    assert masked.shape == (1, 64, 101)

    wave_aug, spec_aug = build_augmentation_modules("all")
    assert wave_aug is not None and spec_aug is not None


def test_custom_2d_cnn_forward() -> None:
    model = MelSpectrogramCNN(num_classes=10)
    x = torch.randn(4, 1, 64, 101)
    logits = model(x)
    assert logits.shape == (4, 10)


def test_wav2vec2_from_scratch_components() -> None:
    waveforms = torch.randn(2, 16_000)
    encoder = TemporalConvFeatureEncoder()
    latent = encoder(waveforms)
    assert latent.shape == (2, 49, 512)

    quantizer = GumbelVectorQuantizer(input_dim=512, num_groups=2, num_vars=320, codebook_dim=256)
    quantizer.train()
    q, div_loss = quantizer(latent, temperature=2.0)
    assert q.shape == (2, 49, 256)
    assert div_loss.ndim == 0

    proj = torch.nn.Linear(256, 512)
    q_proj = proj(q)
    mask = torch.zeros(2, 49, dtype=torch.bool)
    mask[:, 10:15] = True
    loss_fn = Wav2Vec2ContrastiveLoss(temperature=0.1, num_negatives=20)
    c_loss = loss_fn(latent, q_proj, mask)
    assert c_loss.ndim == 0 and torch.isfinite(c_loss)
