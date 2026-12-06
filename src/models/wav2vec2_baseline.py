"""Task 5: Hugging Face Wav2Vec 2.0 baseline classifier wrapper."""

from typing import Optional

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model


class Wav2Vec2SpeechClassifier(nn.Module):
    """Pre-trained Wav2Vec 2.0 backbone with mean pooling and a linear classification head.

    Takes raw 16 kHz waveforms of shape (batch_size, num_samples) normalized per-utterance,
    passes through Wav2Vec2 1D CNN + Transformer encoder, and classifies into 10 commands.
    """

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base",
        num_classes: int = 10,
        freeze_encoder: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = Wav2Vec2Model.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size

        if freeze_encoder:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def normalize_waveform(waveform: torch.Tensor) -> torch.Tensor:
        """Apply zero-mean unit-variance normalization expected by Wav2Vec 2.0."""
        mean = waveform.mean(dim=-1, keepdim=True)
        std = waveform.std(dim=-1, keepdim=True).clamp(min=1e-5)
        return (waveform - mean) / std

    def extract_embeddings(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract mean-pooled contextual embeddings of shape (B, hidden_size)."""
        normed = self.normalize_waveform(waveform)
        outputs = self.backbone(input_values=normed)
        return outputs.last_hidden_state.mean(dim=1)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        embeddings = self.extract_embeddings(waveform)
        return self.classifier(embeddings)


class Wav2Vec2LinearProbe(nn.Module):
    """Lightweight classification head operating on pre-extracted Wav2Vec2 embeddings."""

    def __init__(self, hidden_size: int = 768, num_classes: int = 10, dropout: float = 0.2) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.head(embeddings)
