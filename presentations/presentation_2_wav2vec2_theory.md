---
title: "Presentation 2: Self-Supervised Speech Representation Learning (Wav2Vec 2.0)"
subtitle: "Principles of Machine Intelligence — Project 4 (Task 3: Architectural Breakdown)"
---

# Slide 1: Paradigm Shift — Mel-CNN vs. Wav2Vec 2.0
| Dimension | Task 2: 2D Mel-CNN | Task 3: Wav2Vec 2.0 (`base`) |
| :--- | :--- | :--- |
| **Input** | Fixed 2D Mel-Spectrogram `(1, 64, 101)` | Raw 1D waveform `(1, 16000)` |
| **Front-End** | Fixed STFT + Mel triangular filterbanks | **Learned** 7-layer 1D temporal CNN |
| **Pre-Training** | None (fully supervised) | **Self-supervised** masked contrastive learning |
| **Parameters** | ~0.39M (~1.5 MB) | ~94.4M (~360 MB) |

---

# Slide 2: Raw Waveform Processing via 1D Temporal Convolutions
- **Feature Encoder $f: \mathcal{X} \mapsto \mathcal{Z}$** skips 2D spectrogram conversion completely:
  - 7 blocks of `Conv1d` + `GELU` (`512` channels each).
  - Kernels: `(10, 3, 3, 3, 3, 2, 2)` | Strides: `(5, 2, 2, 2, 2, 2, 2)`.
- **Effective Geometry at 16 kHz:**
  - Total stride = $5 \times 2^6 = 320$ samples (**20 ms** hop).
  - Receptive field = $400$ samples (**25 ms** window).
  - Output for 1-sec audio: **`(B, 49, 512)`** latent speech frames.

---

# Slide 3: Product Quantization & Gumbel-Softmax
- Continuous latents $z_t$ are discretized into target units $q_t$ via $G = 2$ codebooks of $V = 320$ entries ($320^2 = 102{,}400$ combinations).
- **Gumbel-Softmax Straight-Through Estimator:**
  $$p_{g,v} = \frac{\exp((l_{g,v} + n_v)/\tau)}{\sum_k \exp((l_{g,k} + n_k)/\tau)}$$
  - Forward pass picks discrete `argmax` codeword; backward pass differentiates through soft $p_{g,v}$.
- **Diversity Loss $\mathcal{L}_d$:** Maximizes codebook entropy so all $V$ entries stay active and avoid collapse.

---

# Slide 4: Masked Contrastive Loss (InfoNCE)
- Contiguous spans ($M = 10$ frames) are masked before the 12-layer Transformer context network $g: \mathcal{Z}_{\text{masked}} \mapsto \mathcal{C}$.
- For each masked step $t$, distinguish true quantized $q_t$ from $K = 100$ in-utterance distractors:
  $$\mathcal{L}_m = -\log \frac{\exp(\text{sim}(c_t, q_t)/\kappa)}{\sum_{\tilde{q} \in \mathbf{Q}_t} \exp(\text{sim}(c_t, \tilde{q})/\kappa)}, \quad \mathcal{L} = \mathcal{L}_m + \alpha \mathcal{L}_d$$

---

# Slide 5: Reference PyTorch Implementation Verification
- Implemented from scratch in `src/models/wav2vec2_components.py`:
  - `TemporalConvFeatureEncoder` $\rightarrow$ `(B, 16000)` to `(B, 49, 512)`
  - `GumbelVectorQuantizer` $\rightarrow$ `(B, 49, 256)` + scalar `diversity_loss`
  - `Wav2Vec2ContrastiveLoss` $\rightarrow$ masked InfoNCE loss over cosine similarities
- Verified via `pytest` unit tests (`tests/test_pipeline_and_models.py`).
