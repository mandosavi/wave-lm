# Wave-Function Language Modeling: Deep Research & Prototype Blueprint

## 1. Executive Verdict: Can We Build It?

**Yes — with one critical architectural caveat.**
A *pure* global-wave LM (replacing all attention with global FFTs or fixed-state oscillators) hits hard, proven information-theoretic walls on verbatim copying, exact identifier recall, and sharp syntax boundaries. However, a **hybrid wave + local/phase-coherent attention LM** (complex/oscillatory state evolution for continuous global context + sparse/windowed attention for exact discrete lookup) is completely feasible to build and benchmark today, aligns with the strongest 2024–2026 empirical results, and gives genuine advantages on long-range state tracking (parity, modulo arithmetic, nested tracking) and memory scaling.

---

## 2. Ongoing Research Landscape (2021–2026)

### A. Wave Dynamics & Oscillatory State-Space Models
| Paper / Model | Core Mechanism | Key Empirical Findings | Limits / Caveats |
| :--- | :--- | :--- | :--- |
| **LinOSS** (Rusch & Rus, MIT CSAIL, late 2024) | Forced linear harmonic oscillators (2nd-order ODE → 1st-order system), nonnegative diagonal state matrix, associative parallel scan ($O(\log L)$ depth, $O(L)$ work). | Universal approximation for continuous causal operators; beats Mamba & LRU on 50k+ sequence benchmarks. | Focused on continuous/long-range signals; needs discrete-recall pairing for general LLM code/QA tasks. |
| **Dynamic Wave & Hybrid Mixers** (Babarytskyi & Babarytskyi, arXiv:2610.39854, Oct 2026) | Real-valued gated recurrence modeled as a damped harmonic oscillator with input-dependent damping ($\alpha_t$) & cosine phase modulation ($\omega_t, \phi_t$), parallelized via associative scan. | On TinyStories (10.94M params, 4096 ctx): **Hybrid 5.95 PPL** vs Pure Transformer **6.93 PPL** vs Pure Wave **7.26 PPL**. Hoisting elementwise ops yielded **2.53×** layer speedup. | Pure Wave cut peak VRAM **78.7%** vs *unfused* attention (1,404 MB vs 6,601 MB), **but that gap vanished against fused SDPA**. Hybrid inherited the cost of its heavier mixer. |
| **Wavy Transformer** (Noguchi, Oct 2025) | Replaces diffusion-like smoothing of deep attention with 2nd-order wavy dynamics. | Prevents over-smoothing / token uniformity in deep stacks. | Early-stage architectural exploration. |
| **Wave Field LLM** (early 2026) | 1D physical field with damped wave kernel $k(t) = e^{-\alpha t}\cos(\omega t + \phi)$ via $O(L\log L)$ FFT. | Heads self-organize into local grammar vs. long-range context via learnable $(\alpha, \omega, \phi)$. | Pure global convolution still constrained on dynamic content-addressable lookup. |

### B. Complex-Valued, Phase & Interference Architectures
| Paper / Model | Core Mechanism | Key Empirical Findings | Limits / Caveats |
| :--- | :--- | :--- | :--- |
| **Phase-Coherent Transformer / PCT** (Hioki, arXiv:2605.10123 & arXiv:2609.22415, May–Sep 2026) | **Crucial finding:** row-normalized `softmax` destroys phase coherence across depth. Replaces softmax with L2-normalized complex $Q, K$ cosine scores + real-valued, element-independent smooth gating (sigmoid / softplus / tanh+1). Follow-up `2609.22415` interleaves a **bidirectional complex-diagonal Phase-Coherent Linear Recurrence (PCR)** with chunked PCT screening. | Stable to **depth 20**; solves **Path-X** (16k tokens) at **92.71 ± 0.89%** (first genuinely complex network, 91.6% complex params vs. 38.2% in S4). | **Bidirectional only.** No published causal AR LM perplexity, MQAR, or Needle-in-a-Haystack validation. |
| **Megalodon** (Ma et al., arXiv:2404.08801, 2024) | Closest mainstream LLM hybrid: **Complex Exponential Moving Average (CEMA)** feeding into chunked normalized attention. | Scales smoothly to large LMs. | Explicitly ablated attention alternatives and **kept standard softmax** for stability and quality. |
| **Mamba-3** (Lahoti, Dao, Gu et al., arXiv:2603.15569, Mar 2026) | Reintroduces complex-valued SSM state updates — **mapped to real 2×2 block rotations** via a data-dependent RoPE trick absorbed into $B/C$. | Matches Mamba-2 perplexity with **half the state size**; disabling rotations hurts. | Deliberately stays in **real BF16** (no complex residual stream or complex attention). |
| **Complex KDA / CKDA** (arXiv:2609.24797, Sep 2026) | Signed channel-wise gates $\alpha_t \in [-1,1], \beta_t \in [0,2]$ realize 2D rotations / complex conjugate eigenvalue pairs in a real delta update. | Tracks $S_3, S_4, A_4$ in fewer layers; competitive at **1.3B-param LM scale**. | Also stays in real Tensor-Core-friendly space. |
| **Holographic Transformer** (Huang et al., arXiv:2509.19331, Sep 2025) | Relative-phase-modulated attention + coherent superposition + dual-headed decoder to avoid phase collapse. | Strong gains on natively complex signals (PolSAR, wireless channel prediction). | Needed auxiliary dual-head decoder to avoid phase collapse; not validated on AR text/code. |
| **Wave Network** (Zhang & Sheng, arXiv:2411.02674, Nov 2024) | Complex token embeddings (magnitude = global semantics, phase = token-to-global relation); interference & modulation updates. | ~2.4M params; 90.91% (interference) / 91.66% (modulation) on AG News vs. 94.64% BERT-base; 77.3% less VRAM, 85.6% faster training. | **Major caveat:** classification-only (not causal AR); independent replications note simplified variants can collapse toward bag-of-embeddings/energy pooling; unproven scaling laws. |
| **Negative & Complex Eigenvalues in LRNNs** (Grazzi, Siems et al., arXiv:2411.12537, Nov 2024) | Proves why positive-only diagonal LRNNs (e.g., standard Mamba, $\lambda \in [0,1]$) fail at state tracking. | Negative eigenvalues ($\lambda \in [-1,1]$) unlock **parity** & regular languages; **complex eigenvalues** ($\lambda = r e^{i\theta}$, i.e., wave rotations) are *mathematically required* for **modulo-3 counting**. Scales to 1.3B params. | Strongest theoretical justification for wave/rotary states in sequence models. |

### Why Major Labs Haven't Adopted End-to-End Complex Handoffs
1. **Real-valued equivalence:** A complex rotation $r e^{i\theta}$ is isomorphic to a real $2\times 2$ block rotation. `Mamba-3` (RoPE trick) and `CKDA` (signed gates) get complex eigenvalues **without** complex residuals or complex attention.
2. **Tensor Core economics:** No native complex BF16 MMA instructions (4× real matmuls naively, 3× Karatsuba, 2× activation memory). This is why `Mamba-2` (`arXiv:2405.21060`) *deliberately dropped* complex/per-channel diagonal $A$ down to real scalar-identity SSD.
3. **Retrieval spikiness favors softmax:** `Zoology` (`2312.04927`) and `Hedgehog` (`2402.04347`) show exact lookup needs low-entropy weights; non-competing sigmoid attention (`2409.04431`) only matches softmax with delicate QK-norm/bias/scale tuning. `Megalodon` kept softmax for this reason.
4. **Optimization / phase collapse:** Non-holomorphic $\mathbb{C} \to \mathbb{R}$ losses require Wirtinger gradients; gates deleting negative phases collapse long-range retrieval (Hioki, `2605.10123`).
5. **Timing silos:** `Mamba-3` (Mar 2026), `PCT` (May–Sep 2026), `CKDA` (Sep 2026), and `Dynamic Wave` (Oct 2026) all landed within months across separate communities.

### C. Spectral, Fourier & Wavelet Sequence Mixing
| Paper / Model | Core Mechanism | Key Empirical Findings | Limits / Caveats |
| :--- | :--- | :--- | :--- |
| **FNet** (2021) / **AFNO** (2021–2022) | Unparameterized 2D FFT (FNet) or block-diagonal continuous Fourier operator + soft thresholding (AFNO). | $O(L\log L)$ time, linear memory; AFNO fixes FNO high-frequency blur via sparsification. | FNet hits an accuracy ceiling early on reasoning; AFNO shines primarily on continuous spatial-temporal grids (e.g., weather). |
| **Flash STU** (2024) + **FlashFFTConv** | Spectral Transform Units using fixed Hankel-matrix eigenvector filters + hardware-aware matrix-decomposed FFTs on Tensor Cores, interleaved with **sliding-window attention (SWA)**. | Scales to **billion-parameter LLMs**, outperforming S4/Mamba-2 on perplexity & long recall under matched budgets. FlashFFTConv gives up to **7.93×** exact FFT speedup (**62% MFU**). | Requires custom CUDA/Triton fusion to beat FlashAttention-v2 on wall-clock speed. |
| **WaveletGPT** (Verma, 2024) & **LMWT** (Apr 2025) | Multi-scale / multi-rate wavelet transforms (e.g., learnable Haar wavelets) imposed on intermediate LLM states or replacing attention. | Multi-resolution temporal access without parameter blow-up; WaveletGPT reports ~2× faster pre-training convergence. | Haar/wavelet mixing alone still lacks dynamic key-value pointer lookup. |
| **Emergent Wavelet Properties in Transformers** (Ruscio et al., ACL 2025) | Mechanistic study of 1B–12B RoPE LLMs. | **Unifying insight:** RoPE attention heads *spontaneously self-organize* into multi-resolution wavelet-like frequency bands respecting the time-frequency uncertainty principle. | Implies modern LLMs are *already* learning implicit wave decompositions! |

### D. Quantum-Inspired, Binding & Oscillatory Reasoning
- **QLM & CNM** (*Sordoni et al., SIGIR 2013; Li et al., NAACL 2019*): Density-matrix **Quantum Language Models** and **Complex-valued Networks for Matching** encode words with magnitude (importance) + phase (context/modifier superposition) and extract scores via Gleason-style measurement operators. Strong interpretability on IR/matching; **discriminative only**, not built for iterative reasoning or generative language.
- **DisCoCirc & `lambeq` Gen II** (Quantinuum): Scales compositional diagrammatic circuits from sentences to documents (`OncillaParser`, PyTorch autograd support). Strong for structural/formal interpretability; not competitive for open-ended AR generation.
- **GHRR — Generalized Holographic Reduced Representations** (*Yeung et al., arXiv:2405.09689, May 2024*): Extends Fourier HRR (where binding is element-wise complex multiply in frequency space) with **flexible non-commutative binding** ($\text{bind}(A, B) \neq \text{bind}(B, A)$) so order/role/hierarchy survive inside one superposed state. Even shows a GHRR-equivalent operator can replace Transformer attention with higher compositional decoding accuracy.
- **AKOrN — Artificial Kuramoto Oscillatory Neurons** (*Miyato, Löwe, Geiger, Welling — ICLR 2025 Oral*): Replaces static activation units with coupled **Kuramoto phase oscillators** on spheres. **Phase-locking solves dynamic feature binding**, and **running the wave dynamics for more steps at test time** (energy-based settling/voting) dramatically boosts OOD reasoning (e.g., Sudoku). **Closest match to "iterative wave thinking"** — though demonstrated on vision/constraints rather than language.
- **MPO/MPS Tensor Network LLMs** (2024–2026): Practically used to *compress weight matrices* (Matrix Product Operators) and measure entanglement entropy (interpretability), not as a drop-in sequence mixer.
- **Classical HRR / Phasor VSAs**: Circular convolution $\leftrightarrow$ element-wise complex multiply in Fourier domain ($\mathcal{F}(a \circledast b) = \mathcal{F}(a) \odot \mathcal{F}(b)$). Elegant role-filler binding, but standard commutative HRR suffers **superposition crosstalk** as bound pairs exceed capacity ($\propto d / \log N$) — which GHRR partially addresses.

> **Key Gap in Existing Literature:** Nearly every prior paper tests *one* piece in isolation — QLM/CNM do matching only, DisCoCat/lambeq target grammar/NISQ circuits, GHRR targets non-commutative symbolic binding, AKOrN targets vision/constraint settling via phase synchronization, and Mamba-3/CKDA/PCT stay on standard sequence tasks. Combining **phase-interference + non-commutative binding + norm-preserving iterative wave evolution** specifically to test **sample efficiency, contradiction cancellation, extreme extrapolation, and test-time reasoning** (rather than chat perplexity) remains genuinely under-explored.

---

## 3. Four Hard Engineering Constraints (And Failure Modes)

1. **The Copying / Recall Wall** (*Jelassi et al., "Repeat After Me", 2024*; *Zoology*, Arora et al., 2023–2024)
   - Any fixed-size latent state (pure SSM, pure wave recurrence, pure global FFT) is fundamentally bounded on verbatim copying and multi-query associative recall (MQAR) once context exceeds state capacity.
   - **Fix:** Interleave wave layers with **sparse/sliding-window attention (SWA)** or **PCT non-competing attention** (e.g., 3:1 wave-to-attention ratio) plus a short depthwise causal conv (`k=4`) for sharp bigram/token-boundary anchoring.

2. **Time-Frequency Uncertainty ($\Delta t \cdot \Delta \omega \ge \tfrac{1}{2}$)**
   - Global Fourier bases give exact frequency resolution but smear sharp discrete boundaries (brackets `{}`, exact digits, variable names).
   - **Fix:** Prefer **damped / localized waves** ($e^{-\alpha t} e^{i\omega t}$) and **multi-scale wavelets / Haar detail channels** over undamped global sinusoids.

3. **Causal Leakage & Softmax Phase Collapse**
   - Naive `torch.fft.rfft(x)` across sequence length $L$ **leaks future tokens** into past positions (instant cheating in AR training). You must zero-pad to $\ge 2L - 1$ for exact causal linear convolution, or use a causal associative scan.
   - Applying standard row-wise `softmax` over complex inner products destroys phase coherence in deep networks (Hioki, 2026). Use L2-normalized complex cosine similarity + element-independent smooth gating instead.

4. **GPU Hardware Reality Check**
   - **Don't benchmark against unfused attention.** At $L \le 4096$, PyTorch's fused SDPA (`FlashAttention` / `cuDNN`) is fiercely optimized on BF16 Tensor Cores. Babarytskyi (2026) explicitly showed that wave VRAM wins vanish vs. fused SDPA at 4k ctx.
   - **Avoid native `torch.complex64` in matmuls.** Complex matmuls fall out of BF16/FP16 Tensor Cores, incur extra memory traffic, and complicate `torch.compile`. Represent complex states as **real-paired tensors** `(re, im)` (exact $2\times 2$ real rotation matrices) and only upcast to `fp32` inside `torch.fft`.
   - **Avoid pure Born-rule readout $|\psi|^2$ alone.** Squaring amplitudes destroys relative phase signs before the vocab head. Either project linearly from `[re, im]` or combine energy + phase-sensitive real logits.

---

## 4. Recommended Architecture: Hybrid Complex-Oscillator + Phase-Coherent LM

```mermaid
flowchart TD
    T["Discrete Token IDs"] --> E["Complex Embedding: (amp * cos φ, amp * sin φ)<br/>Stored as real-paired (re, im)"]
    E --> B1["Block 1..3: Causal Wave Block<br/>Short Causal Conv (k=4) + Damped Complex Oscillator<br/>(or Zero-Padded Causal FFT Wave Conv)"]
    B1 --> B4["Block 4: Exact-Lookup / Interference Block<br/>Sliding-Window Attention or Phase-Coherent (PCT) Attn"]
    B4 --> R["Repeat Pattern (e.g. 3:1 Wave:Attn)"]
    R --> N["Complex RMSNorm (scale by full complex norm)"]
    N --> C["Collapse / Readout: W_out([re, im]) -> logits<br/>(Optional auxiliary Born-rule energy term)"]
```

### Exact Math Mapping of the Brief's Pipeline
1. **Superposition:** Token $x_t$ maps to `(re, im)` = $(a_t \cos\phi_t, a_t \sin\phi_t)$ where $a_t \in \mathbb{R}_+^d$ and $\phi_t \in (-\pi, \pi]^d$.
2. **Phase & Interference:** Multiplicative phase gating / binding $(a + ib)(c + id) = (ac - bd) + i(ad + bc)$ yields constructive reinforcement when phases align ($\Delta\phi \approx 0$) and destructive cancellation when anti-aligned ($\Delta\phi \approx \pi$).
3. **Wave Evolution (two swappable GPU-friendly mixers):**
   - **Option A — Causal Damped-Wave FFT Conv ($O(L \log L)$):** Learnable kernel $k(t) = e^{-\alpha t} \cos(\omega t + \phi)$ per channel, zero-padded to $N_{\text{fft}} = 2^{\lceil \log_2(2L-1) \rceil}$, gated Hyena-style by input projections.
   - **Option B — Complex-Eigenvalue Associative Scan ($O(L)$ work, $O(\log L)$ depth):**
     $$h_t = \underbrace{r_t e^{i\theta_t}}_{a_t} h_{t-1} + \underbrace{u_t}_{b_t}, \quad r_t = \sigma(\cdot) \in (0, 1), \quad \theta_t \in (-\pi, \pi]$$
     Binary associative operator: $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$. Note: $\theta_t = \pi$ gives negative real eigenvalues (parity); $\theta_t = 2\pi/3$ gives complex eigenvalues (mod-3 counting).
4. **Collapse:** Complex RMSNorm + real linear readout from `[re, im]` (optionally concatenated with $|\psi| = \sqrt{\text{re}^2 + \text{im}^2 + \epsilon}$) → cross-entropy loss over discrete vocabulary.

---

## 5. Minimal Runnable PyTorch Prototype (Strictly Causal, Tensor-Core Friendly)

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- Real-paired complex primitives (BF16/FP16 Tensor-Core safe) ----

def cmul(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


class ComplexRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, re, im):
        # Full complex magnitude preserves phase angle exactly
        rms = torch.rsqrt((re * re + im * im).mean(dim=-1, keepdim=True) + self.eps)
        return re * rms * self.weight, im * rms * self.weight


class ComplexEmbedding(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.log_amp = nn.Embedding(vocab_size, dim)
        self.phase = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.log_amp.weight, mean=0.0, std=0.02)
        nn.init.uniform_(self.phase.weight, -math.pi, math.pi)

    def forward(self, idx):
        amp = F.softplus(self.log_amp(idx))  # strictly >= 0
        phi = self.phase(idx)
        return amp * torch.cos(phi), amp * torch.sin(phi)


# ---- Mixer 1: Strictly Causal Damped-Wave FFT Convolution ----

class CausalWaveFFTConv(nn.Module):
    """
    Input-gated complex damped-wave convolution.
    Zero-padded to next_pow2(2L - 1) so future leakage is mathematically ZERO.
    """
    def __init__(self, dim: int, kernel_size: int = 4, max_len: int = 8192):
        super().__init__()
        self.dim = dim
        # Local sharp-boundary anchor (depthwise causal conv)
        self.local_pad = kernel_size - 1
        self.local_conv = nn.Conv1d(dim * 2, dim * 2, kernel_size, groups=dim * 2)

        # Learnable damped wave parameters per channel
        self.log_alpha = nn.Parameter(torch.linspace(-4.0, -0.5, dim))  # decay rate
        self.omega = nn.Parameter(torch.logspace(-2.0, 0.5, dim))       # angular freq
        self.phi = nn.Parameter(torch.zeros(dim))                       # initial phase

        # Input-dependent interference gates (pre/post modulation)
        self.in_proj = nn.Linear(dim * 2, dim * 4, bias=False)
        self.out_proj = nn.Linear(dim * 2, dim * 2, bias=False)
        self.register_buffer("t_idx", torch.arange(max_len, dtype=torch.float32), persistent=False)

    def forward(self, re, im):
        B, L, D = re.shape
        x = torch.cat([re, im], dim=-1)  # (B, L, 2D)

        # 1. Sharp local boundary pass (strictly causal)
        xl = F.pad(x.transpose(1, 2), (self.local_pad, 0))
        x = self.local_conv(xl).transpose(1, 2)

        # 2. Split into signal u and phase-interference gates g1, g2
        u, g = self.in_proj(x).chunk(2, dim=-1)
        ur, ui = u.chunk(2, dim=-1)
        gr, gi = g.chunk(2, dim=-1)

        # Pre-interference modulation
        sr, si = cmul(ur, ui, gr, gi)

        # 3. Complex damped-wave kernel: k(t) = exp(-alpha * t) * exp(i * (omega * t + phi))
        t = self.t_idx[:L].unsqueeze(0)  # (1, L)
        alpha = F.softplus(self.log_alpha).unsqueeze(-1)  # (D, 1)
        theta = self.omega.unsqueeze(-1) * t + self.phi.unsqueeze(-1)  # (D, L)
        decay = torch.exp(-alpha * t)
        kr = decay * torch.cos(theta)  # (D, L)
        ki = decay * torch.sin(theta)  # (D, L)

        # 4. Exact causal linear convolution in fp32 (BF16 fft is unsupported/noisy)
        fft_len = 1 << (2 * L - 1).bit_length()
        S = torch.complex(sr.float(), si.float()).transpose(1, 2)
        K = torch.complex(kr.float(), ki.float())
        Y = torch.fft.ifft(torch.fft.fft(S, n=fft_len) * torch.fft.fft(K, n=fft_len).unsqueeze(0), n=fft_len)[..., :L]

        yr = Y.real.to(re.dtype).transpose(1, 2)
        yi = Y.imag.to(im.dtype).transpose(1, 2)

        # Post-interference gating + real-paired output projection
        yr, yi = cmul(yr, yi, gr, -gi)
        out = self.out_proj(torch.cat([yr, yi], dim=-1))
        return out.chunk(2, dim=-1)


# ---- Mixer 2: Input-Dependent Complex-Eigenvalue Scan (State Tracking) ----

def complex_assoc_scan(ar, ai, br, bi):
    """
    Parallel Hillis-Steele / Blelloch-style inclusive prefix scan for
    h_t = a_t * h_{t-1} + b_t in real-paired complex arithmetic.
    O(log L) sequential depth. For production, replace with a Triton/CUDA scan.
    """
    L = ar.shape[1]
    pr, pi, qr, qi = ar.clone(), ai.clone(), br.clone(), bi.clone()
    step = 1
    while step < L:
        prev_pr, prev_pi = pr[:, :-step], pi[:, :-step]
        prev_qr, prev_qi = qr[:, :-step], qi[:, :-step]
        cur_pr, cur_pi = pr[:, step:], pi[:, step:]
        cur_qr, cur_qi = qr[:, step:], qi[:, step:]
        # (a2, b2) o (a1, b1) = (a2*a1, a2*b1 + b2)
        npr, npi = cmul(cur_pr, cur_pi, prev_pr, prev_pi)
        nqr, nqi = cmul(cur_pr, cur_pi, prev_qr, prev_qi)
        pr = torch.cat([pr[:, :step], npr], dim=1)
        pi = torch.cat([pi[:, :step], npi], dim=1)
        qr = torch.cat([qr[:, :step], nqr + cur_qr], dim=1)
        qi = torch.cat([qi[:, :step], nqi + cur_qi], dim=1)
        step <<= 1
    return qr, qi


class DynamicComplexWaveScan(nn.Module):
    """
    Input-dependent damping r_t in (0, 1) and phase step theta_t in (-pi, pi].
    Supports negative (theta=pi -> parity) and complex (mod-k) eigenvalues!
    """
    def __init__(self, dim: int):
        super().__init__()
        self.proj_u = nn.Linear(dim * 2, dim * 2, bias=False)
        self.proj_r = nn.Linear(dim * 2, dim, bias=True)
        self.proj_theta = nn.Linear(dim * 2, dim, bias=True)
        self.out_proj = nn.Linear(dim * 2, dim * 2, bias=False)
        nn.init.constant_(self.proj_r.bias, 2.0)  # slow initial decay (~0.88)

    def forward(self, re, im):
        x = torch.cat([re, im], dim=-1)
        ur, ui = self.proj_u(x).chunk(2, dim=-1)
        r = torch.sigmoid(self.proj_r(x))
        theta = math.pi * torch.tanh(self.proj_theta(x))  # full [-pi, pi] range!
        ar, ai = r * torch.cos(theta), r * torch.sin(theta)
        # Note: use fp32 for long scans to prevent phase/norm drift
        hr, hi = complex_assoc_scan(ar.float(), ai.float(), ur.float(), ui.float())
        out = self.out_proj(torch.cat([hr.to(re.dtype), hi.to(im.dtype)], dim=-1))
        return out.chunk(2, dim=-1)


# ---- Mixer 3: Phase-Coherent Non-Competing Attention (PCT-style, Hioki 2026) ----

class PhaseCoherentAttention(nn.Module):
    """
    Causal L2-normalized complex QK cosine attention with real element-independent
    smooth gating (NO row-wise softmax -> preserves phase across depth).
    """
    def __init__(self, dim: int, n_heads: int = 4, eps: float = 1e-6):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.hd = dim // n_heads
        self.eps = eps
        self.qkv = nn.Linear(dim * 2, dim * 6, bias=False)
        self.gate_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 3.0))
        self.gate_bias = nn.Parameter(torch.full((1, n_heads, 1, 1), -1.0))
        self.out_proj = nn.Linear(dim * 2, dim * 2, bias=False)

    def forward(self, re, im):
        B, L, D = re.shape
        x = torch.cat([re, im], dim=-1)
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split_heads(t):
            r, i = t.chunk(2, dim=-1)
            return (r.view(B, L, self.n_heads, self.hd).transpose(1, 2),
                    i.view(B, L, self.n_heads, self.hd).transpose(1, 2))

        qr, qi = split_heads(q)
        kr, ki = split_heads(k)
        vr, vi = split_heads(v)

        # L2-normalize complex Q, K over head dim (ignores raw magnitude, O(1) cosine)
        q_inv = torch.rsqrt((qr * qr + qi * qi).sum(-1, keepdim=True) + self.eps)
        k_inv = torch.rsqrt((kr * kr + ki * ki).sum(-1, keepdim=True) + self.eps)
        qr, qi = qr * q_inv, qi * q_inv
        kr, ki = kr * k_inv, ki * k_inv

        # Re(<q, k*>) = qr @ kr^T + qi @ ki^T  in [-1, 1]
        score = torch.matmul(qr, kr.transpose(-1, -2)) + torch.matmul(qi, ki.transpose(-1, -2))
        gate = torch.sigmoid(self.gate_scale * score + self.gate_bias)
        mask = torch.tril(torch.ones(L, L, device=re.device, dtype=torch.bool))
        # Divide by sqrt(pos) to keep variance bounded without row-competition
        norm = torch.arange(1, L + 1, device=re.device, dtype=gate.dtype).sqrt().view(1, 1, L, 1)
        w = gate.masked_fill(~mask, 0.0) / norm

        yr = torch.matmul(w, vr).transpose(1, 2).contiguous().view(B, L, D)
        yi = torch.matmul(w, vi).transpose(1, 2).contiguous().view(B, L, D)
        out = self.out_proj(torch.cat([yr, yi], dim=-1))
        return out.chunk(2, dim=-1)


# ---- Swappable Hybrid Wave-LM Block & Full Model ----

class WaveLMBlock(nn.Module):
    def __init__(self, dim: int, mixer_type: str = "scan", n_heads: int = 4):
        super().__init__()
        self.norm1 = ComplexRMSNorm(dim)
        if mixer_type == "fft":
            self.mixer = CausalWaveFFTConv(dim)
        elif mixer_type == "scan":
            self.mixer = DynamicComplexWaveScan(dim)
        elif mixer_type == "pct":
            self.mixer = PhaseCoherentAttention(dim, n_heads=n_heads)
        else:
            raise ValueError(mixer_type)
        self.norm2 = ComplexRMSNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim * 2, dim * 8),
            nn.GELU(),
            nn.Linear(dim * 8, dim * 2),
        )

    def forward(self, re, im):
        dr, di = self.mixer(*self.norm1(re, im))
        re, im = re + dr, im + di
        nr, ni = self.norm2(re, im)
        fr, fi = self.ffn(torch.cat([nr, ni], dim=-1)).chunk(2, dim=-1)
        return re + fr, im + fi


class WaveLM(nn.Module):
    def __init__(self, vocab_size: int, dim: int, layout: list[str], n_heads: int = 4):
        super().__init__()
        self.emb = ComplexEmbedding(vocab_size, dim)
        self.blocks = nn.ModuleList([WaveLMBlock(dim, m, n_heads) for m in layout])
        self.norm = ComplexRMSNorm(dim)
        # Linear collapse preserves both amplitude and phase sign (unlike pure |psi|^2)
        self.head = nn.Linear(dim * 2, vocab_size, bias=False)

    def forward(self, idx):
        re, im = self.emb(idx)
        for blk in self.blocks:
            re, im = blk(re, im)
        re, im = self.norm(re, im)
        return self.head(torch.cat([re, im], dim=-1))
```

*(Note: For a production kernel, replace `complex_assoc_scan` with a fused Triton associative scan — e.g., avoiding the intermediate `torch.cat` allocations — and replace `CausalWaveFFTConv` with `FlashFFTConv` or chunked overlap-save FFT. Also, note the subtle bug avoided above: `gate_scale` & `gate_bias` keep gradients clean while scaling by $1/\sqrt{t}$ prevents activation explosion without introducing softmax row-competition.)*

---

## 6. Rigorous Benchmark Suite: The 5-Arm Controlled Falsification Matrix

Instead of comparing only unrelated standalone architectures, run a **strictly controlled 5-arm causal ablation** (all 3:1 recurrence:attention layout, matched `d_model`, depth, local causal conv `k=4`, and near-identical parameter count) to isolate *exactly* what each ingredient buys:

| Arm | Name | Recurrence | Attention / Handoff | What It Isolates |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `real-scalar+softmax` | Real positive decay $r_t \in (0, 1)$ | Real RoPE softmax | Mamba-2-like baseline (no rotations) |
| **2** | `real-rot+softmax` | Real $2\times 2$ rotation $r_t e^{i\theta_t}$ | Real RoPE softmax | Mamba-3 / CKDA-like real rotational hybrid |
| **3** | `real-rot+sigmoid` | Real $2\times 2$ rotation $r_t e^{i\theta_t}$ | Real $L_2$-cosine sigmoid | **Mandatory control:** separates non-competing gating from complex phase |
| **4** | `cplx+csoftmax` | Complex wave scan `(re, im)` | Complex Hermitian softmax | Tests whether row-wise softmax breaks complex phase across handoff |
| **5** | `cplx+pct` | Complex wave scan `(re, im)` | Complex $L_2$-cosine sigmoid (PCT) | End-to-end complex phase-coherent handoff |

**Falsification bar:** If Arm 5 (`cplx+pct`) does **not** beat *both* Arm 2 (`real-rot+softmax`) *and* Arm 3 (`real-rot+sigmoid`), then the end-to-end complex handoff adds complexity without real capability gain over real $2\times 2$ rotational hybrids.

*(Standalone models `transformer`, `wave-fft`, `wave-scan`, `pct`, and `hybrid` remain available in `wave_lm.py` for broader sanity checks.)*

Evaluate on **5 orthogonal axes**:
| Test | Why It Matters | Expected Winner |
| :--- | :--- | :--- |
| **1. Multi-Query Associative Recall (MQAR)** (*Zoology*) | Exposes the exact-lookup gap of fixed-state mixers & non-competing gates. | Softmax arms (`real-rot+softmax` / `transformer`) vs. PCT |
| **2. Parity & Modulo-3 State Tracking** (*Grazzi et al.*) | Directly tests whether $2\times 2$ / complex eigenvalues $\theta \in (-\pi, \pi]$ beat positive scalar decay. | Arms 2–5 ≫ Arm 1 (`real-scalar+softmax`) |
| **3. Bracket Depth & Delimiter Tracking** (*Jelassi et al.*) | Tests sharp discrete boundaries & running stack-like counters. | Arms 2–5 ≈ Transformer |
| **4. TinyStories / Character-Code Perplexity** | Real language + syntax test (run on Colab/GPU for scale). | Hybrid ≈ Transformer > Pure Wave |
| **5. Peak VRAM, Tokens/s, & FLOPs** (Colab GPU) | Real GPU wall-clock comparison against **fused SDPA** (never unfused!). | Pure Wave past $L^*$; real hybrids beat complex on Tensor Cores |

---

## 7. Phased Build Roadmap

- **Phase 1 — Diagnostic Proof (1–2 days, single consumer GPU):**
  Scaffold the prototype above + parameter-matched fused-SDPA Transformer baseline. Run MQAR, Parity/Mod-3, Bracket Depth, and $L$-scaling benchmarks. **Decision gate:** verify `DynamicComplexWaveScan` nails Mod-3 & Parity where standard Transformer/real positive decay fail, and check `Hybrid` beats both pure baselines on combined MQAR + state-tracking.
- **Phase 2 — Hardware & Stability Engineering (1–2 weeks):**
  Replace the pure-PyTorch `complex_assoc_scan` loop with a **fused Triton parallel-scan kernel** (eliminating intermediate tensor allocations — expect the biggest wall-clock jump, similar to Babarytskyi's 2.53× hoist speedup). Add **Sliding-Window** masking to the `PCT`/attention layers so the entire hybrid stack is strictly $O(L)$ memory at inference (bounded KV cache!).
- **Phase 3 — Real Language & Hybrid Ablations (2–4 weeks):**
  Train 20M–150M param models on FineWeb-Edu / TinyStories + Python code snippets. Ablate:
  - Ratio of wave:attention layers (`1:1`, `3:1`, `7:1`)
  - Real-valued damped oscillator vs. full complex-paired state vs. wavelet Haar residual
  - Linear `[re, im]` collapse vs. Born-rule + linear hybrid readout
  - `softmax` vs. PCT non-competing gate inside the attention layers
- **Where a genuine publishable contribution could live:**
  Most papers test *either* complex attention (PCT) *or* real oscillatory SSMs (LinOSS / Dynamic Wave) in isolation. Combining a **phase-coherent complex recurrence** (for full mod-$k$ state tracking + linear memory) with **windowed PCT/softmax attention** (for exact discrete recall) and measuring **fused-kernel wall-clock crossover + exact syntax recall on code** is a genuinely clean, under-explored niche.
