"""
Minimal, strictly-causal Wave-LM prototype, modern fused-SDPA RoPE Transformer
baseline, and the controlled 5-arm causal ablation suite isolating:
  Arm 1: real-scalar+softmax  (Mamba-2-like positive scalar decay + real RoPE softmax)
  Arm 2: real-rot+softmax     (Mamba-3/CKDA-like real 2x2 rotation + real RoPE softmax)
  Arm 3: real-rot+sigmoid     (Real 2x2 rotation + real L2-cosine sigmoid screening)
  Arm 4: cplx+csoftmax        (Complex wave scan + complex Hermitian softmax)
  Arm 5: cplx+pct             (Complex wave scan + complex L2-cosine sigmoid PCT)

All complex states are stored as real-paired tensors (re, im) so linear layers
stay on native BF16/FP16 Tensor Cores. Only FFTs and long associative scans
upcast to fp32 for numerical stability.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Real-paired complex primitives
# ---------------------------------------------------------------------------

def cmul(
    ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(a_r + i a_i)(b_r + i b_i) = (a_r b_r - a_i b_i) + i(a_r b_i + a_i b_r)."""
    return ar * br - ai * bi, ar * bi + ai * br


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class ComplexRMSNorm(nn.Module):
    """Scales (re, im) by full complex magnitude RMS so phase angle is preserved."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rms = torch.rsqrt((re * re + im * im).mean(dim=-1, keepdim=True) + self.eps)
        w = self.weight
        return re * rms * w, im * rms * w


class ComplexEmbedding(nn.Module):
    """Amplitude + phase token embedding returned as real-paired (re, im)."""

    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.log_amp = nn.Embedding(vocab_size, dim)
        self.phase = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.log_amp.weight, mean=0.0, std=0.02)
        nn.init.uniform_(self.phase.weight, -math.pi, math.pi)

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        amp = F.softplus(self.log_amp(idx))
        phi = self.phase(idx)
        return amp * torch.cos(phi), amp * torch.sin(phi)


# ---------------------------------------------------------------------------
# Parallel associative scans (strictly causal, O(log L) sequential depth)
# ---------------------------------------------------------------------------

def real_assoc_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Inclusive prefix scan for h_t = a_t * h_{t-1} + b_t with real a_t, b_t."""
    L = a.shape[1]
    p, q = a, b
    step = 1
    while step < L:
        np = p[:, step:] * p[:, :-step]
        nq = p[:, step:] * q[:, :-step] + q[:, step:]
        p = torch.cat([p[:, :step], np], dim=1)
        q = torch.cat([q[:, :step], nq], dim=1)
        step <<= 1
    return q


def complex_assoc_scan(
    ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inclusive prefix scan for h_t = a_t * h_{t-1} + b_t in real-paired complex math."""
    L = ar.shape[1]
    pr, pi = ar, ai
    qr, qi = br, bi
    step = 1
    while step < L:
        npr, npi = cmul(pr[:, step:], pi[:, step:], pr[:, :-step], pi[:, :-step])
        nqr, nqi = cmul(pr[:, step:], pi[:, step:], qr[:, :-step], qi[:, :-step])
        pr = torch.cat([pr[:, :step], npr], dim=1)
        pi = torch.cat([pi[:, :step], npi], dim=1)
        qr = torch.cat([qr[:, :step], nqr + qr[:, step:]], dim=1)
        qi = torch.cat([qi[:, :step], nqi + qi[:, step:]], dim=1)
        step <<= 1
    return qr, qi


# ---------------------------------------------------------------------------
# Wave / Recurrence Mixers
# ---------------------------------------------------------------------------

class CausalWaveFFTConv(nn.Module):
    """
    Input-gated complex damped-wave convolution.
    Zero-padded to next_pow2(2L - 1) so future token leakage is identically zero.
    """

    def __init__(self, dim: int, kernel_size: int = 4, max_len: int = 8192):
        super().__init__()
        self.dim = dim
        self.local_pad = kernel_size - 1
        self.local_conv = nn.Conv1d(dim * 2, dim * 2, kernel_size, groups=dim * 2)

        self.log_alpha = nn.Parameter(torch.linspace(-4.0, -0.5, dim))
        self.omega = nn.Parameter(torch.logspace(-2.0, 0.5, dim))
        self.phi = nn.Parameter(torch.zeros(dim))

        self.in_proj = nn.Linear(dim * 2, dim * 4, bias=False)
        self.out_proj = nn.Linear(dim * 2, dim * 2, bias=False)
        self.register_buffer("t_idx", torch.arange(max_len, dtype=torch.float32), persistent=False)

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, L, _ = re.shape
        x = torch.cat([re, im], dim=-1)
        xl = F.pad(x.transpose(1, 2), (self.local_pad, 0))
        x = self.local_conv(xl).transpose(1, 2)

        u, g = self.in_proj(x).chunk(2, dim=-1)
        ur, ui = u.chunk(2, dim=-1)
        gr, gi = g.chunk(2, dim=-1)
        sr, si = cmul(ur, ui, gr, gi)

        if L <= self.t_idx.numel():
            t = self.t_idx[:L].unsqueeze(0)
        else:
            t = torch.arange(L, device=re.device, dtype=torch.float32).unsqueeze(0)
        alpha = F.softplus(self.log_alpha).unsqueeze(-1)
        theta = self.omega.unsqueeze(-1) * t + self.phi.unsqueeze(-1)
        decay = torch.exp(-alpha * t)
        kr = decay * torch.cos(theta)
        ki = decay * torch.sin(theta)

        fft_len = 1 << (2 * L - 1).bit_length()
        S = torch.complex(sr.float(), si.float()).transpose(1, 2)
        K = torch.complex(kr.float(), ki.float())
        Y = torch.fft.ifft(
            torch.fft.fft(S, n=fft_len) * torch.fft.fft(K, n=fft_len).unsqueeze(0),
            n=fft_len,
        )[..., :L]

        yr = Y.real.to(re.dtype).transpose(1, 2)
        yi = Y.imag.to(im.dtype).transpose(1, 2)

        yr, yi = cmul(yr, yi, gr, -gi)
        out = self.out_proj(torch.cat([yr, yi], dim=-1))
        return out.chunk(2, dim=-1)


class RealScalarScan(nn.Module):
    """Arm 1 recurrence: strictly positive scalar decay r_t in (0, 1), zero rotation."""

    def __init__(self, d_model: int, local_kernel: int = 4):
        super().__init__()
        self.local_pad = local_kernel - 1
        self.local_conv = nn.Conv1d(d_model, d_model, local_kernel, groups=d_model)
        self.proj_u = nn.Linear(d_model, d_model, bias=False)
        self.proj_r = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.constant_(self.proj_r.bias, 2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xl = F.pad(x.transpose(1, 2), (self.local_pad, 0))
        x = self.local_conv(xl).transpose(1, 2)
        u = self.proj_u(x)
        r = torch.sigmoid(self.proj_r(x))
        h = real_assoc_scan(r.float(), u.float()).to(x.dtype)
        return self.out_proj(h)


class RealRotationalScan(nn.Module):
    """
    Arms 2 & 3 recurrence: real-valued 2x2 block rotation (Mamba-3 / CKDA style)
    operating on a standard real residual stream. Exact same parameter count as
    RealScalarScan (d_model/2 pairs of (r_t, theta_t) vs d_model scalar r_t).
    """

    def __init__(self, d_model: int, local_kernel: int = 4):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for 2x2 block rotations")
        c_dim = d_model // 2
        self.local_pad = local_kernel - 1
        self.local_conv = nn.Conv1d(d_model, d_model, local_kernel, groups=d_model)
        self.proj_u = nn.Linear(d_model, d_model, bias=False)
        self.proj_r = nn.Linear(d_model, c_dim, bias=True)
        self.proj_theta = nn.Linear(d_model, c_dim, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.constant_(self.proj_r.bias, 2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xl = F.pad(x.transpose(1, 2), (self.local_pad, 0))
        x = self.local_conv(xl).transpose(1, 2)
        ur, ui = self.proj_u(x).chunk(2, dim=-1)
        r = torch.sigmoid(self.proj_r(x))
        theta = math.pi * torch.tanh(self.proj_theta(x))
        ar = r * torch.cos(theta)
        ai = r * torch.sin(theta)
        hr, hi = complex_assoc_scan(ar.float(), ai.float(), ur.float(), ui.float())
        return self.out_proj(torch.cat([hr.to(x.dtype), hi.to(x.dtype)], dim=-1))


class RealMixedScan(nn.Module):
    """
    Mixed-channel real recurrence: half positive scalar decay channels (r_t in (0, 1))
    for monotonic counters/recall, half 2x2 rotational channels (r_t e^{i theta_t}) for
    cyclic state tracking. Exact parameter parity with RealScalarScan & RealRotationalScan.
    """

    def __init__(self, d_model: int, local_kernel: int = 4):
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError("d_model must be divisible by 4 for 50/50 scalar/rotational split")
        self.scalar_dim = d_model // 2
        self.rot_dim = d_model - self.scalar_dim
        self.c_dim = self.rot_dim // 2

        self.local_pad = local_kernel - 1
        self.local_conv = nn.Conv1d(d_model, d_model, local_kernel, groups=d_model)
        self.proj_u = nn.Linear(d_model, d_model, bias=False)
        self.proj_r = nn.Linear(d_model, self.scalar_dim + self.c_dim, bias=True)
        self.proj_theta = nn.Linear(d_model, self.c_dim, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.constant_(self.proj_r.bias, 2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xl = F.pad(x.transpose(1, 2), (self.local_pad, 0))
        x = self.local_conv(xl).transpose(1, 2)

        u_scalar, u_rot = self.proj_u(x).split([self.scalar_dim, self.rot_dim], dim=-1)
        r_all = torch.sigmoid(self.proj_r(x))
        r_scalar, r_rot = r_all.split([self.scalar_dim, self.c_dim], dim=-1)

        h_scalar = real_assoc_scan(r_scalar.float(), u_scalar.float()).to(x.dtype)

        ur, ui = u_rot.chunk(2, dim=-1)
        theta = math.pi * torch.tanh(self.proj_theta(x))
        ar = r_rot * torch.cos(theta)
        ai = r_rot * torch.sin(theta)
        hr, hi = complex_assoc_scan(ar.float(), ai.float(), ur.float(), ui.float())

        h = torch.cat([h_scalar, hr.to(x.dtype), hi.to(x.dtype)], dim=-1)
        return self.out_proj(h)


class DynamicComplexWaveScan(nn.Module):
    """Arms 4 & 5 recurrence: complex-eigenvalue scan inside the complex residual stream."""

    def __init__(self, dim: int, local_kernel: int = 4):
        super().__init__()
        self.local_pad = local_kernel - 1
        self.local_conv = nn.Conv1d(dim * 2, dim * 2, local_kernel, groups=dim * 2)
        self.proj_u = nn.Linear(dim * 2, dim * 2, bias=False)
        self.proj_r = nn.Linear(dim * 2, dim, bias=True)
        self.proj_theta = nn.Linear(dim * 2, dim, bias=True)
        self.out_proj = nn.Linear(dim * 2, dim * 2, bias=False)
        nn.init.constant_(self.proj_r.bias, 2.0)

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([re, im], dim=-1)
        xl = F.pad(x.transpose(1, 2), (self.local_pad, 0))
        x = self.local_conv(xl).transpose(1, 2)

        ur, ui = self.proj_u(x).chunk(2, dim=-1)
        r = torch.sigmoid(self.proj_r(x))
        theta = math.pi * torch.tanh(self.proj_theta(x))
        ar = r * torch.cos(theta)
        ai = r * torch.sin(theta)

        hr, hi = complex_assoc_scan(ar.float(), ai.float(), ur.float(), ui.float())
        out = self.out_proj(torch.cat([hr.to(re.dtype), hi.to(im.dtype)], dim=-1))
        return out.chunk(2, dim=-1)


class MixedComplexWaveScan(nn.Module):
    """
    Mixed-channel complex recurrence: half positive scalar decay channels (separate
    real/imag positive decays, no rotation) and half complex rotational channels
    (r_t e^{i theta_t}). Exact parameter parity with DynamicComplexWaveScan & RealMixedScan.
    """

    def __init__(self, dim: int, local_kernel: int = 4):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("complex dim must be even for 50/50 scalar/rotational split")
        self.scalar_dim = dim // 2
        self.rot_dim = dim - self.scalar_dim

        self.local_pad = local_kernel - 1
        self.local_conv = nn.Conv1d(dim * 2, dim * 2, local_kernel, groups=dim * 2)
        self.proj_u = nn.Linear(dim * 2, dim * 2, bias=False)
        self.proj_r = nn.Linear(dim * 2, 2 * self.scalar_dim + self.rot_dim, bias=True)
        self.proj_theta = nn.Linear(dim * 2, self.rot_dim, bias=True)
        self.out_proj = nn.Linear(dim * 2, dim * 2, bias=False)
        nn.init.constant_(self.proj_r.bias, 2.0)

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([re, im], dim=-1)
        xl = F.pad(x.transpose(1, 2), (self.local_pad, 0))
        x = self.local_conv(xl).transpose(1, 2)

        ur, ui = self.proj_u(x).chunk(2, dim=-1)
        ur_s, ur_r = ur.split([self.scalar_dim, self.rot_dim], dim=-1)
        ui_s, ui_r = ui.split([self.scalar_dim, self.rot_dim], dim=-1)

        r_all = torch.sigmoid(self.proj_r(x))
        r_s, r_rot = r_all.split([2 * self.scalar_dim, self.rot_dim], dim=-1)

        u_s = torch.cat([ur_s, ui_s], dim=-1)
        h_s = real_assoc_scan(r_s.float(), u_s.float()).to(re.dtype)
        hr_s, hi_s = h_s.chunk(2, dim=-1)

        theta = math.pi * torch.tanh(self.proj_theta(x))
        ar = r_rot * torch.cos(theta)
        ai = r_rot * torch.sin(theta)
        hr_r, hi_r = complex_assoc_scan(ar.float(), ai.float(), ur_r.float(), ui_r.float())

        hr = torch.cat([hr_s, hr_r.to(re.dtype)], dim=-1)
        hi = torch.cat([hi_s, hi_r.to(im.dtype)], dim=-1)
        out = self.out_proj(torch.cat([hr, hi], dim=-1))
        return out.chunk(2, dim=-1)


# ---------------------------------------------------------------------------
# Attention Mixers (Real Softmax, Real Sigmoid, Complex Softmax, Complex PCT)
# ---------------------------------------------------------------------------

def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack([out1, out2], dim=-1).flatten(-2)


def _causal_mask_and_counts(
    L: int, device: torch.device, window_size: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.arange(L, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    if window_size is not None:
        mask = (diff >= 0) & (diff < window_size)
        counts = torch.clamp(idx + 1, max=window_size)
    else:
        mask = diff >= 0
        counts = idx + 1
    return mask, counts


class CausalRoPEAttention(nn.Module):
    """Real causal RoPE attention via PyTorch fused SDPA (supports optional sliding window)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        window_size: int | None = None,
        max_len: int = 8192,
    ):
        super().__init__()
        if d_model % n_heads != 0 or (d_model // n_heads) % 2 != 0:
            raise ValueError("d_model must be divisible by n_heads with even head_dim")
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.window_size = window_size
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cache", freqs.cos().view(1, 1, max_len, -1), persistent=False)
        self.register_buffer("sin_cache", freqs.sin().view(1, 1, max_len, -1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.hd).transpose(1, 2)

        if L <= self.cos_cache.shape[2]:
            cos = self.cos_cache[:, :, :L].to(x.dtype)
            sin = self.sin_cache[:, :, :L].to(x.dtype)
        else:
            inv_freq = 1.0 / (
                10000.0 ** (torch.arange(0, self.hd, 2, device=x.device, dtype=torch.float32) / self.hd)
            )
            freqs = torch.outer(torch.arange(L, device=x.device, dtype=torch.float32), inv_freq)
            cos = freqs.cos().view(1, 1, L, -1).to(x.dtype)
            sin = freqs.sin().view(1, 1, L, -1).to(x.dtype)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if self.window_size is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            mask, _ = _causal_mask_and_counts(L, x.device, self.window_size)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out_proj(y.transpose(1, 2).contiguous().view(B, L, D))


class RealCosineSigmoidAttention(nn.Module):
    """
    Arm 3 mandatory control: exact real-valued analogue of PhaseCoherentAttention.
    L2-normalized real cosine QK similarity + smooth element-independent real sigmoid
    gating + 1/sqrt(count) variance scaling (NO softmax, NO complex residual stream).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        window_size: int | None = None,
        eps: float = 1e-6,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.window_size = window_size
        self.eps = eps

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.gate_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 3.0))
        self.gate_bias = nn.Parameter(torch.full((1, n_heads, 1, 1), -1.0))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.hd).transpose(1, 2)

        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + self.eps)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + self.eps)

        score = torch.matmul(q, k.transpose(-1, -2))
        gate = torch.sigmoid(self.gate_scale * score + self.gate_bias)
        mask, counts = _causal_mask_and_counts(L, x.device, self.window_size)
        w = gate.masked_fill(~mask, 0.0) / counts.to(gate.dtype).sqrt().view(1, 1, L, 1)

        y = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(y)


class ComplexSoftmaxAttention(nn.Module):
    """
    Arm 4 control: causal row-wise softmax over real part of complex Hermitian
    inner product Re(<q, k*>) / sqrt(hd), testing whether softmax destroys phase.
    """

    def __init__(self, dim: int, n_heads: int = 4, window_size: int | None = None):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.hd = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.hd * 2)  # matches real head dim 2*hd variance
        self.window_size = window_size
        self.qkv = nn.Linear(dim * 2, dim * 6, bias=False)
        self.out_proj = nn.Linear(dim * 2, dim * 2, bias=False)

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = re.shape
        q, k, v = self.qkv(torch.cat([re, im], dim=-1)).chunk(3, dim=-1)

        def split_heads(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            r, i = t.chunk(2, dim=-1)
            return (
                r.view(B, L, self.n_heads, self.hd).transpose(1, 2),
                i.view(B, L, self.n_heads, self.hd).transpose(1, 2),
            )

        qr, qi = split_heads(q)
        kr, ki = split_heads(k)
        vr, vi = split_heads(v)

        score = (torch.matmul(qr, kr.transpose(-1, -2)) + torch.matmul(qi, ki.transpose(-1, -2))) * self.scale
        mask, _ = _causal_mask_and_counts(L, re.device, self.window_size)
        w = F.softmax(score.masked_fill(~mask, float("-inf")), dim=-1)

        yr = torch.matmul(w, vr).transpose(1, 2).contiguous().view(B, L, D)
        yi = torch.matmul(w, vi).transpose(1, 2).contiguous().view(B, L, D)
        out = self.out_proj(torch.cat([yr, yi], dim=-1))
        return out.chunk(2, dim=-1)


class PhaseCoherentAttention(nn.Module):
    """
    Arm 5: Causal L2-normalized complex QK cosine similarity with smooth real gating
    (PCT-style, Hioki 2026: NO row-wise softmax, preserves phase across depth).
    """

    def __init__(
        self,
        dim: int,
        n_heads: int = 4,
        window_size: int | None = None,
        eps: float = 1e-6,
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.hd = dim // n_heads
        self.window_size = window_size
        self.eps = eps

        self.qkv = nn.Linear(dim * 2, dim * 6, bias=False)
        self.gate_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 3.0))
        self.gate_bias = nn.Parameter(torch.full((1, n_heads, 1, 1), -1.0))
        self.out_proj = nn.Linear(dim * 2, dim * 2, bias=False)

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = re.shape
        q, k, v = self.qkv(torch.cat([re, im], dim=-1)).chunk(3, dim=-1)

        def split_heads(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            r, i = t.chunk(2, dim=-1)
            return (
                r.view(B, L, self.n_heads, self.hd).transpose(1, 2),
                i.view(B, L, self.n_heads, self.hd).transpose(1, 2),
            )

        qr, qi = split_heads(q)
        kr, ki = split_heads(k)
        vr, vi = split_heads(v)

        q_inv = torch.rsqrt((qr * qr + qi * qi).sum(dim=-1, keepdim=True) + self.eps)
        k_inv = torch.rsqrt((kr * kr + ki * ki).sum(dim=-1, keepdim=True) + self.eps)
        qr, qi = qr * q_inv, qi * q_inv
        kr, ki = kr * k_inv, ki * k_inv

        score = torch.matmul(qr, kr.transpose(-1, -2)) + torch.matmul(qi, ki.transpose(-1, -2))
        gate = torch.sigmoid(self.gate_scale * score + self.gate_bias)
        mask, counts = _causal_mask_and_counts(L, re.device, self.window_size)
        w = gate.masked_fill(~mask, 0.0) / counts.to(gate.dtype).sqrt().view(1, 1, L, 1)

        yr = torch.matmul(w, vr).transpose(1, 2).contiguous().view(B, L, D)
        yi = torch.matmul(w, vi).transpose(1, 2).contiguous().view(B, L, D)
        out = self.out_proj(torch.cat([yr, yi], dim=-1))
        return out.chunk(2, dim=-1)


# ---------------------------------------------------------------------------
# Blocks & Models
# ---------------------------------------------------------------------------

class RealBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        mixer_type: str,
        n_heads: int = 4,
        window_size: int | None = None,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        if mixer_type == "scalar":
            self.mixer: nn.Module = RealScalarScan(d_model)
        elif mixer_type == "rot":
            self.mixer = RealRotationalScan(d_model)
        elif mixer_type == "mix":
            self.mixer = RealMixedScan(d_model)
        elif mixer_type == "softmax":
            self.mixer = CausalRoPEAttention(d_model, n_heads=n_heads, window_size=window_size)
        elif mixer_type == "sigmoid":
            self.mixer = RealCosineSigmoidAttention(d_model, n_heads=n_heads, window_size=window_size)
        else:
            raise ValueError(f"Unknown real mixer_type: {mixer_type}")

        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class RealLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        layout: Sequence[str],
        n_heads: int = 4,
        window_size: int | None = None,
    ):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [RealBlock(d_model, m, n_heads=n_heads, window_size=window_size) for m in layout]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


class WaveLMBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        mixer_type: str = "scan",
        n_heads: int = 4,
        window_size: int | None = None,
    ):
        super().__init__()
        self.norm1 = ComplexRMSNorm(dim)
        if mixer_type == "fft":
            self.mixer: nn.Module = CausalWaveFFTConv(dim)
        elif mixer_type == "scan":
            self.mixer = DynamicComplexWaveScan(dim)
        elif mixer_type == "mix-scan":
            self.mixer = MixedComplexWaveScan(dim)
        elif mixer_type == "csoftmax":
            self.mixer = ComplexSoftmaxAttention(dim, n_heads=n_heads, window_size=window_size)
        elif mixer_type == "pct":
            self.mixer = PhaseCoherentAttention(dim, n_heads=n_heads, window_size=window_size)
        else:
            raise ValueError(f"Unknown complex mixer_type: {mixer_type}")

        self.norm2 = ComplexRMSNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim * 2, dim * 8),
            nn.GELU(),
            nn.Linear(dim * 8, dim * 2),
        )

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dr, di = self.mixer(*self.norm1(re, im))
        re, im = re + dr, im + di
        nr, ni = self.norm2(re, im)
        fr, fi = self.ffn(torch.cat([nr, ni], dim=-1)).chunk(2, dim=-1)
        return re + fr, im + fi


class WaveLM(nn.Module):
    """Complex-paired LM where complex dim = d_model // 2 (residual width = d_model)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        layout: Sequence[str],
        n_heads: int = 4,
        window_size: int | None = None,
    ):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for real-paired complex states")
        c_dim = d_model // 2
        self.emb = ComplexEmbedding(vocab_size, c_dim)
        self.blocks = nn.ModuleList(
            [WaveLMBlock(c_dim, m, n_heads=n_heads, window_size=window_size) for m in layout]
        )
        self.norm = ComplexRMSNorm(c_dim)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        re, im = self.emb(idx)
        for blk in self.blocks:
            re, im = blk(re, im)
        re, im = self.norm(re, im)
        return self.head(torch.cat([re, im], dim=-1))


# ---------------------------------------------------------------------------
# Factory & helper
# ---------------------------------------------------------------------------

ABLATION_ARMS = [
    "real-scalar+softmax",  # Arm 1: Mamba-2-like baseline
    "real-rot+softmax",     # Arm 2: Mamba-3/CKDA-like real 2x2 rotations
    "real-rot+sigmoid",     # Arm 3: real non-competing control
    "cplx+csoftmax",        # Arm 4: complex scan + complex softmax handoff
    "cplx+pct",             # Arm 5: end-to-end complex phase-coherent handoff
]

MIXED_ARMS = [
    "real-mix+softmax",     # 50/50 scalar decay + 2x2 rotation + RoPE softmax
    "real-mix+sigmoid",     # 50/50 scalar decay + 2x2 rotation + L2-cosine sigmoid
    "cplx-mix+pct",         # 50/50 scalar decay + complex rotation + PCT
]

STANDALONE_MODELS = ["transformer", "wave-fft", "wave-scan", "pct", "hybrid"]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _hybrid_layout(rec: str, attn: str, n_layers: int) -> list[str]:
    return [attn if (i + 1) % 4 == 0 else rec for i in range(n_layers)]


def build_model(
    name: str,
    vocab_size: int,
    d_model: int = 128,
    n_layers: int = 4,
    n_heads: int = 4,
    window_size: int | None = None,
) -> nn.Module:
    # Controlled 5-arm falsification suite
    if name == "real-scalar+softmax":
        return RealLM(vocab_size, d_model, _hybrid_layout("scalar", "softmax", n_layers), n_heads, window_size)
    if name == "real-rot+softmax":
        return RealLM(vocab_size, d_model, _hybrid_layout("rot", "softmax", n_layers), n_heads, window_size)
    if name == "real-rot+sigmoid":
        return RealLM(vocab_size, d_model, _hybrid_layout("rot", "sigmoid", n_layers), n_heads, window_size)
    if name == "cplx+csoftmax":
        return WaveLM(vocab_size, d_model, _hybrid_layout("scan", "csoftmax", n_layers), n_heads, window_size)
    if name == "cplx+pct":
        return WaveLM(vocab_size, d_model, _hybrid_layout("scan", "pct", n_layers), n_heads, window_size)

    # Mixed-channel (50/50 scalar decay + rotational) ablation arms
    if name == "real-mix+softmax":
        return RealLM(vocab_size, d_model, _hybrid_layout("mix", "softmax", n_layers), n_heads, window_size)
    if name == "real-mix+sigmoid":
        return RealLM(vocab_size, d_model, _hybrid_layout("mix", "sigmoid", n_layers), n_heads, window_size)
    if name == "cplx-mix+pct":
        return WaveLM(vocab_size, d_model, _hybrid_layout("mix-scan", "pct", n_layers), n_heads, window_size)

    # Standalone reference architectures
    if name == "transformer":
        return RealLM(vocab_size, d_model, ["softmax"] * n_layers, n_heads, window_size)
    if name == "wave-fft":
        return WaveLM(vocab_size, d_model, ["fft"] * n_layers, n_heads, window_size)
    if name == "wave-scan":
        return WaveLM(vocab_size, d_model, ["scan"] * n_layers, n_heads, window_size)
    if name == "pct":
        return WaveLM(vocab_size, d_model, ["pct"] * n_layers, n_heads, window_size)
    if name == "hybrid":
        return WaveLM(vocab_size, d_model, _hybrid_layout("scan", "pct", n_layers), n_heads, window_size)

    raise ValueError(f"Unknown model name: {name}")
