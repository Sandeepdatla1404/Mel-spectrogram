# Task 3: Open-Source Model Architectural Breakdown — Wav2Vec 2.0

**Course:** Principles of Machine Intelligence (MTech)  
**Project:** Project 4 — Speech (Mel-Spectrogram Audio Classifier vs. Self-Supervised Speech Baselines)  
**Selected Reference Model:** Wav2Vec 2.0 (`facebook/wav2vec2-base`)  
**Reference Implementation:** [`src/models/wav2vec2_components.py`](../src/models/wav2vec2_components.py)

---

## 1. Motivation & Architectural Overview

Traditional speech classifiers (such as our Task 2 2D CNN) rely on hand-crafted acoustic front-ends—converting 1D audio waveforms into 2D Short-Time Fourier Transform (STFT) or Mel-Spectrogram images—and require large labeled datasets for supervised training. **Wav2Vec 2.0** (Baevski et al., NeurIPS 2020) eliminates both hand-crafted spectral features and heavy label dependence by learning contextual speech representations directly from **raw time-domain waveforms** via **self-supervised contrastive pre-training** over masked latent speech units.

```mermaid
flowchart LR
    W["Raw Waveform X (B, 16000)"] --> FE["1D Conv Feature Encoder f: X -> Z"]
    Z["Latent Features Z (B, 49, 512)"] --> MASK["Span Masking (p=0.065, M=10)"]
    MASK --> TR["12-Layer Transformer Context Network g: Z_masked -> C"]
    Z --> VQ["Gumbel-Softmax Product Quantizer h: Z -> Q"]
    TR --> LOSS["Contrastive Loss L_m (c_t vs q_t + K=100 distractors)"]
    VQ --> LOSS
    VQ --> DIV["Codebook Diversity Loss L_d"]
```

---

## 2. Raw Waveform Processing via 1D Temporal Convolutions

Instead of computing a 2D STFT/Mel filterbank, Wav2Vec 2.0 feeds raw 16 kHz audio $X \in \mathbb{R}^{B \times 1 \times T_{\text{samples}}}$ (normalized to zero mean and unit variance per utterance) into a **7-layer 1D Convolutional Feature Encoder** $f: \mathcal{X} \mapsto \mathcal{Z}$:

| Layer | Output Channels | Kernel Width ($k_i$) | Stride ($s_i$) | Normalization & Activation |
| :--- | :---: | :---: | :---: | :--- |
| Conv Block 1 | 512 | 10 | 5 | GroupNorm (1 group = LayerNorm) + GELU |
| Conv Block 2 | 512 | 3 | 2 | GELU |
| Conv Block 3 | 512 | 3 | 2 | GELU |
| Conv Block 4 | 512 | 3 | 2 | GELU |
| Conv Block 5 | 512 | 3 | 2 | GELU |
| Conv Block 6 | 512 | 2 | 2 | GELU |
| Conv Block 7 | 512 | 2 | 2 | GELU |

### Effective Receptive Field & Frame Rate
- **Total Downsampling Stride:**
  $$\prod_{i=1}^{7} s_i = 5 \times 2^6 = 320 \text{ samples} \implies \frac{320}{16{,}000\text{ Hz}} = 20\text{ ms frame hop}$$
- **Total Receptive Field:**
  Computing backwards from layer 7 ($R_7 = 2$) using $R_{i-1} = s_i (R_i - 1) + k_i$ yields **$R_0 = 400$ samples** ($\frac{400}{16{,}000} = 25\text{ ms}$ window).
- For a 1-second Speech Commands clip ($T_{\text{samples}} = 16{,}000$), the 1D CNN outputs $T_{\text{frames}} = 49$ latent vectors $z_t \in \mathbb{R}^{512}$, closely mirroring the temporal resolution of a 25 ms / 10–20 ms STFT front-end, except the basis filters are **learned end-to-end** rather than fixed as Mel triangles.
- Relative positional information is injected via a **grouped convolutional positional embedding** (`kernel_size=128`, `groups=16`) added to the projected latent sequence before the 12-layer Transformer Encoder (`d_model=768`, `12 heads`, `~94.4M` parameters total).

---

## 3. Product Quantization Module & Gumbel-Softmax

Because speech is continuous, Wav2Vec 2.0 cannot directly predict discrete subword tokens during self-supervised pre-training. Instead, unmasked encoder latents $z_t$ are discretized into finite speech units $q_t$ via **Product Quantization** across $G = 2$ independent codebooks, each containing $V = 320$ learnable codeword vectors $e \in \mathbb{R}^{V \times (d/G)}$:

1. **Codebook Capacity:** Choosing one entry from each of the $G=2$ groups yields $V^G = 320^2 = 102{,}400$ distinct compositional acoustic units.
2. **Differentiable Discrete Selection (Gumbel-Softmax):**
   A linear projection maps $z_t \in \mathbb{R}^{512}$ to logits $l \in \mathbb{R}^{G \times V}$. Using the Gumbel-Softmax reparameterization (Jang et al., 2017):
   $$p_{g, v} = \frac{\exp\left((l_{g,v} + n_v) / \tau\right)}{\sum_{k=1}^{V} \exp\left((l_{g,k} + n_k) / \tau\right)}, \quad n_v = -\log(-\log(u_v)), \; u_v \sim \mathcal{U}(0, 1)$$
   where temperature $\tau$ anneals from $2.0 \to 0.5$ over pre-training.
3. **Straight-Through Estimator (STE):**
   During the forward pass, the argmax one-hot index $i_g = \arg\max_v p_{g,v}$ selects the discrete codeword $e_{g, i_g}$; during backpropagation, gradients flow smoothly through the soft Gumbel-Softmax probabilities $p_{g,v}$:
   $$\tilde{p}_{g} = \text{one\_hot}(i_g) + p_g - \text{stop\_gradient}(p_g)$$
   The selected vectors from all $G$ groups are concatenated and linearly projected to $q_t \in \mathbb{R}^{d}$.
4. **Preventing Codebook Collapse (Diversity Loss $\mathcal{L}_d$):**
   Without regularization, the quantizer could collapse onto a tiny subset of codewords. Wav2Vec 2.0 maximizes the entropy of the averaged softmax distribution $\bar{p}_g = \frac{1}{B T}\sum_{b,t} p_{g,b,t}$:
   $$\mathcal{L}_d = \frac{1}{G V} \sum_{g=1}^{G} \left( V - \exp\left( - \sum_{v=1}^{V} \bar{p}_{g,v} \log \bar{p}_{g,v} \right) \right)$$

---

## 4. Contrastive Pre-Training Objective (InfoNCE)

During pre-training, contiguous spans of $M=10$ frames (starting with probability $p=0.065$) are replaced with a shared learnable mask vector before entering the Transformer context network $g: \mathcal{Z}_{\text{masked}} \mapsto \mathcal{C}$.

For every masked time step $t$, the model must identify the true quantized target $q_t$ among a candidate set $\mathbf{Q}_t = \{q_t\} \cup \{\tilde{q}_1, \dots, \tilde{q}_K\}$ containing $K = 100$ distractors uniformly sampled from **other masked time steps within the same utterance**:

$$\mathcal{L}_m = - \log \frac{\exp\left(\text{sim}(c_t, q_t) / \kappa\right)}{\sum_{\tilde{q} \in \mathbf{Q}_t} \exp\left(\text{sim}(c_t, \tilde{q}) / \kappa\right)}$$

where $\kappa = 0.1$ is the temperature logit scale and $\text{sim}(a, b)$ is cosine similarity:

$$\text{sim}(a, b) = \frac{a^\top b}{\|a\|_2 \|b\|_2}$$

The total self-supervised pre-training objective balances contrastive discrimination and uniform codebook usage ($\alpha = 0.1$):

$$\mathcal{L} = \mathcal{L}_m + \alpha \, \mathcal{L}_d$$

### Why This Works for Speech
- **Why Contrastive vs. Reconstruction?** Reconstructing raw waveform samples via $L_1/L_2$ MSE wastes capacity on speaker pitch, phase, and background micro-variations. Contrastive prediction over quantized units forces $c_t$ to capture **phonetic and linguistic structure** invariant to irrelevant acoustic nuisance factors.
- **Why Masking Spans?** Individual 20 ms frames are highly correlated; masking 10-frame spans (~200 ms, roughly syllable length) prevents trivial interpolation and forces long-range contextual reasoning across the Transformer layers.

---

## 5. Practical Implementation Mapping

Our repository includes a standalone, unit-tested PyTorch implementation of all three core mechanisms in [`src/models/wav2vec2_components.py`](../src/models/wav2vec2_components.py):
- `TemporalConvFeatureEncoder`: Exact 7-layer 1D CNN converting `(B, 16000)` waveforms into `(B, 49, 512)` latent frames.
- `GumbelVectorQuantizer`: Multi-group codebook lookup with Gumbel-Softmax STE and perplexity-based `diversity_loss`.
- `Wav2Vec2ContrastiveLoss`: Masked InfoNCE loss over cosine similarities with $K$ negative distractors.
