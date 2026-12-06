"""Task 3: Reference PyTorch implementation of Wav2Vec 2.0 core components.

Implements from scratch:
1. TemporalConvFeatureEncoder: 7-layer 1D CNN processing raw 16 kHz audio waveforms.
2. GumbelVectorQuantizer: Product quantization with Gumbel-Softmax and diversity loss.
3. Wav2Vec2ContrastiveLoss: InfoNCE contrastive loss over true quantized target vs K distractors.
"""

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalConvBlock1D(nn.Module):
    """Single 1D temporal convolution block with LayerNorm and GELU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        use_layer_norm: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            bias=False,
        )
        self.norm = nn.GroupNorm(num_groups=1, num_channels=out_channels) if use_layer_norm else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class TemporalConvFeatureEncoder(nn.Module):
    """7-layer 1D CNN feature encoder matching Wav2Vec 2.0 Base specification.

    Conv specs: [(512, 10, 5), (512, 3, 2) x 4, (512, 2, 2) x 2]
    Total receptive field: 400 samples (25 ms at 16 kHz)
    Total downsampling stride: 320 samples (20 ms at 16 kHz)
    """

    BASE_CONFIG: List[Tuple[int, int, int]] = [
        (512, 10, 5),
        (512, 3, 2),
        (512, 3, 2),
        (512, 3, 2),
        (512, 3, 2),
        (512, 2, 2),
        (512, 2, 2),
    ]

    def __init__(self, conv_layers: List[Tuple[int, int, int]] | None = None) -> None:
        super().__init__()
        layers_cfg = conv_layers or self.BASE_CONFIG
        blocks = []
        in_ch = 1
        for idx, (out_ch, kernel, stride) in enumerate(layers_cfg):
            blocks.append(
                TemporalConvBlock1D(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=kernel,
                    stride=stride,
                    use_layer_norm=(idx == 0),
                )
            )
            in_ch = out_ch
        self.conv_layers = nn.Sequential(*blocks)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode raw waveform (B, T_samples) -> latent frames (B, T_frames, 512)."""
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)
        features = self.conv_layers(waveform)  # (B, C, T_frames)
        return features.transpose(1, 2)        # (B, T_frames, C)


class GumbelVectorQuantizer(nn.Module):
    """Product Vector Quantization module using Gumbel-Softmax straight-through estimator.

    Splits latent representations across G codebooks, each with V entries of dimension
    (codebook_dim // G), concatenates chosen entries, and projects to output_dim.
    """

    def __init__(
        self,
        input_dim: int = 512,
        num_groups: int = 2,
        num_vars: int = 320,
        codebook_dim: int = 256,
    ) -> None:
        super().__init__()
        if codebook_dim % num_groups != 0:
            raise ValueError("codebook_dim must be divisible by num_groups")
        self.num_groups = num_groups
        self.num_vars = num_vars
        self.entry_dim = codebook_dim // num_groups

        self.weight_proj = nn.Linear(input_dim, num_groups * num_vars)
        # Learnable codebook vectors of shape (1, G, V, entry_dim)
        self.codebook = nn.Parameter(
            torch.FloatTensor(1, num_groups, num_vars, self.entry_dim).uniform_(-0.1, 0.1)
        )

    def forward(
        self, x: torch.Tensor, temperature: float = 2.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize latent frames (B, T, D).

        Returns:
            quantized: Tensor of shape (B, T, codebook_dim).
            diversity_loss: Scalar entropy-based codebook utilization loss.
        """
        bsz, seq_len, _ = x.shape
        logits = self.weight_proj(x).view(bsz * seq_len, self.num_groups, self.num_vars)

        if self.training:
            # Differentiable hard sample via Gumbel-Softmax straight-through estimator
            hard_probs = F.gumbel_softmax(logits, tau=temperature, hard=True, dim=-1)
        else:
            indices = logits.argmax(dim=-1, keepdim=True)
            hard_probs = torch.zeros_like(logits).scatter_(-1, indices, 1.0)

        # Soft probabilities for diversity loss (codebook perplexity maximization)
        soft_probs = F.softmax(logits, dim=-1)
        avg_probs = soft_probs.mean(dim=0)  # (G, V)
        perplexity = torch.exp(-(avg_probs * torch.log(avg_probs.clamp(min=1e-7))).sum(dim=-1))
        diversity_loss = (self.num_vars - perplexity.sum() / self.num_groups) / self.num_vars

        # Select codebook entries: (B*T, G, V, 1) * (1, G, V, entry_dim) -> sum over V
        selected = (hard_probs.unsqueeze(-1) * self.codebook).sum(dim=2)
        quantized = selected.view(bsz, seq_len, self.num_groups * self.entry_dim)
        return quantized, diversity_loss


class Wav2Vec2ContrastiveLoss(nn.Module):
    """InfoNCE contrastive loss distinguishing true target q_t from K distractors."""

    def __init__(self, temperature: float = 0.1, num_negatives: int = 100) -> None:
        super().__init__()
        self.temperature = temperature
        self.num_negatives = num_negatives

    def forward(
        self,
        context_reps: torch.Tensor,
        quantized_targets: torch.Tensor,
        mask_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked contrastive loss over masked positions.

        Args:
            context_reps: Transformer output (B, T, D)
            quantized_targets: Projected quantized targets (B, T, D)
            mask_indices: Boolean mask (B, T) indicating masked time steps
        """
        bsz, seq_len, dim = context_reps.shape
        masked_c = context_reps[mask_indices]        # (N_masked, D)
        masked_q = quantized_targets[mask_indices]   # (N_masked, D)
        n_masked = masked_c.size(0)
        if n_masked == 0:
            return context_reps.sum() * 0.0

        # Sample K distractors from quantized targets within the batch
        flat_q = quantized_targets.reshape(-1, dim)
        neg_idx = torch.randint(0, flat_q.size(0), (n_masked, self.num_negatives), device=flat_q.device)
        negatives = flat_q[neg_idx]                  # (N_masked, K, D)

        candidates = torch.cat([masked_q.unsqueeze(1), negatives], dim=1)  # (N_masked, 1 + K, D)
        logits = F.cosine_similarity(masked_c.unsqueeze(1), candidates, dim=-1) / self.temperature
        labels = torch.zeros(n_masked, dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, labels)
