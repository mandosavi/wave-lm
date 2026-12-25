"""
Wave-LM v3 — Tri-Algebraic Hybrid (keeping ONLY verified survivors from v1, v2,
and the independent Gemini Hydrogen XHigh audit):

  1. Real residual stream (nn.Embedding + RMSNorm — zero ComplexEmbedding tax!)
  2. TriAlgebraicScan (3-way exact-parameter-parity parallel prefix scan):
       - ~1/3 positive scalar decay    (counters, memory anchor)
       - ~1/3 U(1) 2D rotation         (parity, mod-k cyclic tracking)
       - ~1/3 SU(2) unit quaternions   (surjective exp map, non-abelian order!)
     EXACT gate parameter parity with RealScalarScan, RealRotationalScan, and RealMixedScan!
  3. Attention options (all 1/L mean-normalized where non-softmax, zero 1/sqrt(L) bugs!):
       - softmax-nope     : standard fused-SDPA NoPE softmax
       - diff-transformer : Microsoft Diff Transformer (arXiv:2410.05258)
                            Softmax_1(Q1 K1^T) - lambda * Softmax_2(Q2 K2^T)
       - signed-1L        : single-map L2-cosine signed cancellation (w in [-1, 1]) / L
       - dual-attn        : half heads fused softmax-nope + half heads signed-1L
  4. Optional stimulus-injected weight-tied loop (K test-time steps).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from wave_lm import (
    RMSNorm,
    RealMixedScan,
    _causal_mask_and_counts,
    complex_assoc_scan,
    count_parameters,
    real_assoc_scan,
)


# ---------------------------------------------------------------------------
# Surjective SU(2) unit-quaternion primitives (no Cayley -1 singularity!)
# ---------------------------------------------------------------------------

def quat_mul(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Non-commutative Hamilton product (..., 4) x (..., 4) -> (..., 4)."""
    pw, px, py, pz = p.unbind(dim=-1)
    qw, qx, qy, qz = q.unbind(dim=-1)
    return torch.stack(
        [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ],
        dim=-1,
    )


def quat_exp(v: torch.Tensor) -> torch.Tensor:
    """
    Surjective exponential map R^3 -> SU(2) unit quaternions:
      exp(v) = (cos ||v||, sin(||v||)/||v|| * v).
    Reaches -1 = (-1, 0, 0, 0) cleanly at ||v|| = pi and 180-deg reflections at ||v|| = pi/2!
    """
    r2 = (v * v).sum(dim=-1, keepdim=True)
    r = torch.sqrt(r2 + 1e-12)
    sinc = torch.where(r < 1e-4, 1.0 - r2 / 6.0, torch.sin(r) / r)
    return torch.cat([torch.cos(r), sinc * v], dim=-1)


def quat_assoc_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Inclusive parallel prefix scan for non-commutative quaternion affine recurrence:
        h_t = a_t (*) h_{t-1} + b_t
    where a, b have shape (B, L, G, 4). O(log L) sequential depth.
    """
    L = a.shape[1]
    p, q = a, b
    step = 1
    while step < L:
        np = quat_mul(p[:, step:], p[:, :-step])
        nq = quat_mul(p[:, step:], q[:, :-step]) + q[:, step:]
        p = torch.cat([p[:, :step], np], dim=1)
        q = torch.cat([q[:, :step], nq], dim=1)
        step <<= 1
    return q


# ---------------------------------------------------------------------------
# 3-Way Mixed Recurrence: Scalar + U(1) Rotation + SU(2) Quaternion Scan
# ---------------------------------------------------------------------------

class TriAlgebraicScan(nn.Module):
    """
    Splits d_model channels cleanly into ~1/3 scalar, ~1/3 U(1), ~1/3 SU(2) quaternions.
    Total gate outputs == scalar_dim + 2*u1_pairs + 4*su2_groups == d_model EXACTLY,
    matching RealScalarScan / RealRotationalScan / RealMixedScan to the exact parameter!
    """

    def __init__(self, d_model: int, local_kernel: int = 4, su2_unitary: bool = False):
        super().__init__()
        if d_model < 12:
            raise ValueError(f"d_model ({d_model}) must be >= 12 for 3-way split")
        self.su2_groups = max(1, round(d_model / 12))
        self.u1_pairs = max(1, round(d_model / 6))
        self.su2_dim = 4 * self.su2_groups
        self.u1_dim = 2 * self.u1_pairs
        self.scalar_dim = d_model - self.u1_dim - self.su2_dim
        if self.scalar_dim <= 0:
            raise ValueError(f"Invalid split for d_model={d_model}")

        self.su2_unitary = su2_unitary
        self.local_pad = local_kernel - 1
        self.local_conv = nn.Conv1d(d_model, d_model, local_kernel, groups=d_model)
        self.proj_u = nn.Linear(d_model, d_model, bias=False)
        # Exact d_model gate outputs: [scalar_r, u1_r, su2_r, u1_theta, su2_vx, su2_vy, su2_vz]
        self.proj_r = nn.Linear(d_model, self.scalar_dim + self.u1_pairs + self.su2_groups, bias=True)
        self.proj_ang = nn.Linear(d_model, self.u1_pairs + 3 * self.su2_groups, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.constant_(self.proj_r.bias, 2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        x = self.local_conv(F.pad(x.transpose(1, 2), (self.local_pad, 0))).transpose(1, 2)

        u_s, u_u1, u_q = self.proj_u(x).split([self.scalar_dim, self.u1_dim, self.su2_dim], dim=-1)
        r_all = torch.sigmoid(self.proj_r(x))
        r_s, r_u1, r_q = r_all.split([self.scalar_dim, self.u1_pairs, self.su2_groups], dim=-1)
        ang_all = self.proj_ang(x)
        th_u1, v_q = ang_all.split([self.u1_pairs, 3 * self.su2_groups], dim=-1)

        # 1. Positive scalar decay (counters & memory anchor)
        h_s = real_assoc_scan(r_s.float(), u_s.float()).to(x.dtype)

        # 2. U(1) 2D rotation (parity, mod-k cyclic tracking)
        ur, ui = u_u1.chunk(2, dim=-1)
        theta = math.pi * torch.tanh(th_u1)
        hr, hi = complex_assoc_scan(
            (r_u1 * torch.cos(theta)).float(),
            (r_u1 * torch.sin(theta)).float(),
            ur.float(),
            ui.float(),
        )
        h_u1 = torch.cat([hr.to(x.dtype), hi.to(x.dtype)], dim=-1)

        # 3. SU(2) unit-quaternion non-commutative evolution (order-sensitive!)
        q_rot = quat_exp(v_q.view(B, L, self.su2_groups, 3).float())
        if not self.su2_unitary:
            q_rot = r_q.float().unsqueeze(-1) * q_rot
        h_q = quat_assoc_scan(q_rot, u_q.view(B, L, self.su2_groups, 4).float())
        h_q = h_q.to(x.dtype).reshape(B, L, self.su2_dim)

        return self.out_proj(torch.cat([h_s, h_u1, h_q], dim=-1))


# ---------------------------------------------------------------------------
# Attention Modules: NoPE Softmax, Diff Transformer, Signed-1L, Dual-Head
# ---------------------------------------------------------------------------

class DiffTransformerAttention(nn.Module):
    """
    Faithful parameter-matched Differential Transformer attention (Ye et al., arXiv:2410.05258):
      - Splits head dim into Q1, Q2 and K1, K2 (each hd // 2 -> EXACT same qkv params as softmax!)
      - A = Softmax(Q1 K1^T / sqrt(hd/2)) - lambda * Softmax(Q2 K2^T / sqrt(hd/2))
      - Group/Head RMSNorm scaled by (1 - lambda_init)
    """

    def __init__(self, d_model: int, n_heads: int = 4, layer_idx: int = 0, causal: bool = True, eps: float = 1e-6):
        super().__init__()
        if d_model % n_heads != 0 or (d_model // n_heads) % 2 != 0:
            raise ValueError("d_model must divide by n_heads with even head_dim")
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.sub_hd = self.hd // 2
        self.scale = 1.0 / math.sqrt(self.sub_hd)
        self.causal = causal

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Paper lambda schedule (1-indexed layer l in 1..L): lambda_init(l) = 0.8 - 0.6 * exp(-0.3 * l)
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * (layer_idx + 1))
        self.lambda_q1 = nn.Parameter(torch.randn(self.sub_hd) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(self.sub_hd) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(self.sub_hd) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(self.sub_hd) * 0.1)
        self.subln = RMSNorm(self.hd, eps=eps)

    def _compute_lambda(self) -> torch.Tensor:
        l1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1))
        l2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2))
        return l1 - l2 + self.lambda_init

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, 2, self.sub_hd)
        k = k.view(B, L, self.n_heads, 2, self.sub_hd)
        q1, q2 = q[:, :, :, 0].transpose(1, 2), q[:, :, :, 1].transpose(1, 2)
        k1, k2 = k[:, :, :, 0].transpose(1, 2), k[:, :, :, 1].transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.hd).transpose(1, 2)

        s1 = torch.matmul(q1, k1.transpose(-1, -2)) * self.scale
        s2 = torch.matmul(q2, k2.transpose(-1, -2)) * self.scale
        if self.causal:
            mask, _ = _causal_mask_and_counts(L, x.device, None)
            s1 = s1.masked_fill(~mask, float("-inf"))
            s2 = s2.masked_fill(~mask, float("-inf"))

        lam = self._compute_lambda()
        w = F.softmax(s1, dim=-1) - lam * F.softmax(s2, dim=-1)
        y = torch.matmul(w, v)
        y = self.subln(y) * (1.0 - self.lambda_init)
        return self.out_proj(y.transpose(1, 2).contiguous().view(B, L, D))


class SoftmaxNoPEAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, causal: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.causal = causal
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.out_proj(y.transpose(1, 2).contiguous().view(B, L, D))


class Signed1LAttention(nn.Module):
    """Single-map 1/L mean-normalized signed L2-cosine attention (w in [-1, +1] / L)."""

    def __init__(self, d_model: int, n_heads: int = 4, causal: bool = True, smooth: bool = False, eps: float = 1e-6):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.causal = causal
        self.smooth = smooth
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

        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + self.eps)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + self.eps)
        c = torch.matmul(q, k.transpose(-1, -2))
        mag = torch.sqrt(c * c + self.eps)
        sgn = torch.tanh(self.gate_scale * c) if self.smooth else (c * torch.rsqrt(c * c + self.eps))
        gate = torch.sigmoid(self.gate_scale * mag + self.gate_bias)
        if self.causal:
            mask, counts = _causal_mask_and_counts(L, x.device, None)
            gate = gate.masked_fill(~mask, 0.0) / counts.to(gate.dtype).view(1, 1, L, 1)
        else:
            gate = gate / float(L)
        y = torch.matmul(gate * sgn, v).transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(y)


class DualHeadAttention(nn.Module):
    """
    Exact parameter-matched dual-head attention:
      - First n_soft heads: fused-SDPA softmax-nope (exact lookup / copying)
      - Last  n_sign heads: signed 1/L cosine attention (direct cancellation!)
    """

    def __init__(self, d_model: int, n_heads: int = 4, causal: bool = True, smooth: bool = True, eps: float = 1e-6):
        super().__init__()
        if n_heads < 2 or d_model % n_heads != 0:
            raise ValueError("DualHeadAttention requires n_heads >= 2 dividing d_model")
        self.n_heads = n_heads
        self.n_soft = n_heads // 2
        self.n_sign = n_heads - self.n_soft
        self.hd = d_model // n_heads
        self.causal = causal
        self.smooth = smooth
        self.eps = eps

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.gate_scale = nn.Parameter(torch.full((1, self.n_sign, 1, 1), 3.0))
        self.gate_bias = nn.Parameter(torch.full((1, self.n_sign, 1, 1), -1.0))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.hd).transpose(1, 2)

        # Lookup heads (softmax-nope, fused SDPA)
        y_soft = F.scaled_dot_product_attention(
            q[:, : self.n_soft], k[:, : self.n_soft], v[:, : self.n_soft], is_causal=self.causal
        )

        # Cancellation heads (signed-1L)
        qs, ks, vs = q[:, self.n_soft :], k[:, self.n_soft :], v[:, self.n_soft :]
        qs = qs * torch.rsqrt((qs * qs).sum(-1, keepdim=True) + self.eps)
        ks = ks * torch.rsqrt((ks * ks).sum(-1, keepdim=True) + self.eps)
        c = torch.matmul(qs, ks.transpose(-1, -2))
        mag = torch.sqrt(c * c + self.eps)
        sgn = torch.tanh(self.gate_scale * c) if self.smooth else (c * torch.rsqrt(c * c + self.eps))
        gate = torch.sigmoid(self.gate_scale * mag + self.gate_bias)
        if self.causal:
            mask, counts = _causal_mask_and_counts(L, x.device, None)
            gate = gate.masked_fill(~mask, 0.0) / counts.to(gate.dtype).view(1, 1, L, 1)
        else:
            gate = gate / float(L)
        y_sign = torch.matmul(gate * sgn, vs)

        y = torch.cat([y_soft, y_sign], dim=1).transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(y)


# ---------------------------------------------------------------------------
# Unified Wave-LM v3 Block & Model
# ---------------------------------------------------------------------------

class WaveV3Block(nn.Module):
    def __init__(self, d_model: int, mixer_type: str, layer_idx: int = 0, n_heads: int = 4, mlp_mult: int = 4):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        if mixer_type == "mix2":
            self.mixer: nn.Module = RealMixedScan(d_model)
        elif mixer_type == "tri":
            self.mixer = TriAlgebraicScan(d_model, su2_unitary=False)
        elif mixer_type == "tri-u":
            self.mixer = TriAlgebraicScan(d_model, su2_unitary=True)
        elif mixer_type == "softmax":
            self.mixer = SoftmaxNoPEAttention(d_model, n_heads=n_heads, causal=True)
        elif mixer_type == "diff":
            self.mixer = DiffTransformerAttention(d_model, n_heads=n_heads, layer_idx=layer_idx, causal=True)
        elif mixer_type == "signed":
            self.mixer = Signed1LAttention(d_model, n_heads=n_heads, causal=True, smooth=False)
        elif mixer_type == "signed-smooth":
            self.mixer = Signed1LAttention(d_model, n_heads=n_heads, causal=True, smooth=True)
        elif mixer_type == "dual":
            self.mixer = DualHeadAttention(d_model, n_heads=n_heads, causal=True, smooth=True)
        else:
            raise ValueError(f"Unknown v3 mixer_type: {mixer_type}")

        self.mlp = (
            nn.Sequential(nn.Linear(d_model, d_model * mlp_mult), nn.GELU(), nn.Linear(d_model * mlp_mult, d_model))
            if mlp_mult > 0
            else None
        )
        self.norm2 = RMSNorm(d_model) if self.mlp is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        if self.mlp is not None and self.norm2 is not None:
            x = x + self.mlp(self.norm2(x))
        return x


class WaveV3LM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, layout: Sequence[str], n_heads: int = 4, mlp_mult: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [WaveV3Block(d_model, m, layer_idx=i, n_heads=n_heads, mlp_mult=mlp_mult) for i, m in enumerate(layout)]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


def _hybrid(rec: str, attn: str, n_layers: int) -> list[str]:
    return [attn if (i + 1) % 4 == 0 else rec for i in range(n_layers)]


V3_MODELS = [
    "transformer-nope",
    "diff-transformer",
    "signed-1L",
    "signed-smooth",
    "dual-attn",
    "mix2+softmax",
    "tri+softmax",
    "wave-v3",          # tri-3way + dual-head (softmax + signed-smooth)
    "wave-v3-u",        # tri-3way (unitary SU(2)) + dual-head
]


def build_v3_model(name: str, vocab_size: int, d_model: int = 64, n_layers: int = 4, n_heads: int = 4, mlp_mult: int = 4) -> nn.Module:
    if name == "transformer-nope":
        return WaveV3LM(vocab_size, d_model, ["softmax"] * n_layers, n_heads, mlp_mult)
    if name == "diff-transformer":
        return WaveV3LM(vocab_size, d_model, ["diff"] * n_layers, n_heads, mlp_mult)
    if name == "signed-1L":
        return WaveV3LM(vocab_size, d_model, ["signed"] * n_layers, n_heads, mlp_mult)
    if name == "signed-smooth":
        return WaveV3LM(vocab_size, d_model, ["signed-smooth"] * n_layers, n_heads, mlp_mult)
    if name == "dual-attn":
        return WaveV3LM(vocab_size, d_model, ["dual"] * n_layers, n_heads, mlp_mult)
    if name == "mix2+softmax":
        return WaveV3LM(vocab_size, d_model, _hybrid("mix2", "softmax", n_layers), n_heads, mlp_mult)
    if name == "tri+softmax":
        return WaveV3LM(vocab_size, d_model, _hybrid("tri", "softmax", n_layers), n_heads, mlp_mult)
    if name == "wave-v3":
        return WaveV3LM(vocab_size, d_model, _hybrid("tri", "dual", n_layers), n_heads, mlp_mult)
    if name == "wave-v3-u":
        return WaveV3LM(vocab_size, d_model, _hybrid("tri-u", "dual", n_layers), n_heads, mlp_mult)
    raise ValueError(f"Unknown v3 model: {name}")


__all__ = [
    "V3_MODELS",
    "quat_mul",
    "quat_exp",
    "quat_assoc_scan",
    "TriAlgebraicScan",
    "DiffTransformerAttention",
    "Signed1LAttention",
    "DualHeadAttention",
    "WaveV3LM",
    "build_v3_model",
    "count_parameters",
]
