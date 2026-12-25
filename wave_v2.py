"""
Wave-LM v2 Prototype — Testing quantum/wave analogies for reasoning:
  Track A (Wave Algebra):
    - PhaseTransportAttention: full complex <q, k*> with relative-phase value transport
      (preserves Im(<q, k*>) so anti-aligned clues cancel destructively).
    - HRRBindingScan: commutative U(1) role-filler binding control (complex multiply).
    - GHRRBindingScan: non-commutative U(2) unitary 2x2 matrix binding via exact
      closed-form Cayley transform (guaranteed unitary, associative parallel scan).
  Track B (Wave Dynamics / Iterative Thinking):
    - KuramotoWaveBlock: AKOrN-style coupled oscillators on unit spheres with
      tangent-space projection, exact norm preservation, energy readout, and
      configurable test-time iterations K.
  Mandatory Real Controls:
    - Real baselines from frozen wave_lm.py (transformer, real-mix+softmax, real-mix+sigmoid)
    - LoopedRealTransformer: weight-tied real Transformer run K steps (isolates
      Kuramoto oscillator dynamics from plain looping!).

All v2 models accept mlp_mult in {0, 1, 4} and readout in {"linear", "born", "hybrid"}.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from wave_lm import (
    CausalRoPEAttention,
    ComplexEmbedding,
    ComplexRMSNorm,
    RMSNorm,
    RealCosineSigmoidAttention,
    RealMixedScan,
    _causal_mask_and_counts,
    cmul,
    complex_assoc_scan,
    count_parameters,
)


# ---------------------------------------------------------------------------
# Readout / Collapse helper (linear | born | hybrid)
# ---------------------------------------------------------------------------

class WaveReadout(nn.Module):
    """Maps paired (re, im) wave state to vocabulary logits."""

    def __init__(self, c_dim: int, vocab_size: int, mode: str = "linear", eps: float = 1e-6):
        super().__init__()
        if mode not in {"linear", "born", "hybrid"}:
            raise ValueError(f"Unknown readout mode: {mode}")
        self.mode = mode
        self.eps = eps
        in_dim = c_dim * 2 if mode == "linear" else (c_dim if mode == "born" else c_dim * 3)
        self.proj = nn.Linear(in_dim, vocab_size, bias=False)

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> torch.Tensor:
        if self.mode == "linear":
            feat = torch.cat([re, im], dim=-1)
        elif self.mode == "born":
            feat = re * re + im * im
        else:
            amp = torch.sqrt(re * re + im * im + self.eps)
            feat = torch.cat([re, im, amp], dim=-1)
        return self.proj(feat)


def _make_mlp(dim: int, mlp_mult: int) -> nn.Module | None:
    if mlp_mult <= 0:
        return None
    hidden = dim * mlp_mult
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))


# ---------------------------------------------------------------------------
# Track A.1: Full Complex Phase-Transport Attention (true cancellation!)
# ---------------------------------------------------------------------------

class PhaseTransportAttention(nn.Module):
    """
    Upgrades v1 PhaseCoherentAttention by keeping the FULL complex inner product
    <q, k*> = (qr.kr + qi.ki) + i(qi.kr - qr.ki) and transporting value phases
    by the unit relative phasor e^{i delta_phi}.
    When q, k are anti-aligned (delta_phi = pi), identical values cancel EXACTLY to 0.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int = 4,
        causal: bool = True,
        window_size: int | None = None,
        eps: float = 1e-6,
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.hd = dim // n_heads
        self.causal = causal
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

        # Full complex Hermitian inner product <q, k*>
        cr = torch.matmul(qr, kr.transpose(-1, -2)) + torch.matmul(qi, ki.transpose(-1, -2))
        ci = torch.matmul(qi, kr.transpose(-1, -2)) - torch.matmul(qr, ki.transpose(-1, -2))

        mag_sq = cr * cr + ci * ci
        mag = torch.sqrt(mag_sq + self.eps)
        inv_mag = torch.rsqrt(mag_sq + self.eps)
        # Unit phasor e^{i delta_phi}
        pr, pi = cr * inv_mag, ci * inv_mag

        gate = torch.sigmoid(self.gate_scale * mag + self.gate_bias)
        if self.causal:
            mask, counts = _causal_mask_and_counts(L, re.device, self.window_size)
            gate = gate.masked_fill(~mask, 0.0)
            norm = counts.to(gate.dtype).sqrt().view(1, 1, L, 1)
        else:
            norm = math.sqrt(float(L))

        w = gate / norm
        wr, wi = w * pr, w * pi

        # Complex phase-transport aggregation: (wr + i wi) @ (vr + i vi)
        yr = torch.matmul(wr, vr) - torch.matmul(wi, vi)
        yi = torch.matmul(wr, vi) + torch.matmul(wi, vr)

        yr = yr.transpose(1, 2).contiguous().view(B, L, D)
        yi = yi.transpose(1, 2).contiguous().view(B, L, D)
        out = self.out_proj(torch.cat([yr, yi], dim=-1))
        return out.chunk(2, dim=-1)


# ---------------------------------------------------------------------------
# Track A.2: Commutative HRR vs. Non-Commutative GHRR U(2) Binding Scans
# ---------------------------------------------------------------------------

def cayley_u2(params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Maps 4 real parameters (..., 4) -> exact 2x2 unitary complex matrix U = (I - S)^{-1}(I + S)
    where S = [[i*a, c + i*d], [-c + i*d, i*b]] is skew-Hermitian (S^dag = -S).
    Returns (Ur, Ui) each of shape (..., 2, 2). Guaranteed U^dag @ U = I with zero singular det.
    """
    a, b, c, d = params.unbind(dim=-1)
    # I - S = [[1 - ia, -c - id], [c - id, 1 - ib]]
    # I + S = [[1 + ia,  c + id], [-c + id, 1 + ib]]
    # det(I - S) = (1 - ia)(1 - ib) + (c^2 + d^2)
    dr = (1.0 - a * b) + (c * c + d * d)
    di = -(a + b)
    inv_norm = 1.0 / (dr * dr + di * di)
    idr = dr * inv_norm
    idi = -di * inv_norm

    # (I - S)^{-1} = inv_det * [[1 - ib, c + id], [-c + id, 1 - ia]]
    # Numerator N = [[1 - ib, c + id], [-c + id, 1 - ia]] @ [[1 + ia, c + id], [-c + id, 1 + ib]]
    # Precompute common terms: cd2 = c^2 + d^2
    cd2 = c * c + d * d
    # N00 = (1 - ib)(1 + ia) - (c^2 + d^2)
    n00r = (1.0 + a * b) - cd2
    n00i = a - b
    # N01 = (1 - ib)(c + id) + (c + id)(1 + ib) = 2*(c + id)
    n01r = 2.0 * c
    n01i = 2.0 * d
    # N10 = (-c + id)(1 + ia) + (1 - ia)(-c + id) = 2*(-c + id)
    n10r = -2.0 * c
    n10i = 2.0 * d
    # N11 = -(c^2 + d^2) + (1 - ia)(1 + ib)
    n11r = (1.0 + a * b) - cd2
    n11i = b - a

    u00r, u00i = cmul(idr, idi, n00r, n00i)
    u01r, u01i = cmul(idr, idi, n01r, n01i)
    u10r, u10i = cmul(idr, idi, n10r, n10i)
    u11r, u11i = cmul(idr, idi, n11r, n11i)

    ur = torch.stack([torch.stack([u00r, u01r], dim=-1), torch.stack([u10r, u11r], dim=-1)], dim=-2)
    ui = torch.stack([torch.stack([u00i, u01i], dim=-1), torch.stack([u10i, u11i], dim=-1)], dim=-2)
    return ur, ui


def mat2_mul(
    ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Complex 2x2 matrix product (..., 2, 2) @ (..., 2, 2)."""
    cr = torch.matmul(ar, br) - torch.matmul(ai, bi)
    ci = torch.matmul(ar, bi) + torch.matmul(ai, br)
    return cr, ci


def mat2_vec(
    ar: torch.Tensor, ai: torch.Tensor, vr: torch.Tensor, vi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Complex 2x2 matrix-vector product (..., 2, 2) @ (..., 2)."""
    yr = (ar * vr.unsqueeze(-2) - ai * vi.unsqueeze(-2)).sum(dim=-1)
    yi = (ar * vi.unsqueeze(-2) + ai * vr.unsqueeze(-2)).sum(dim=-1)
    return yr, yi


def mat2_assoc_scan(
    ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Parallel inclusive prefix scan for non-commutative 2x2 complex affine recurrence:
        h_t = A_t @ h_{t-1} + b_t
    A_t shape: (B, L, G, 2, 2), b_t shape: (B, L, G, 2).
    O(log L) sequential depth.
    """
    L = ar.shape[1]
    pr, pi = ar, ai
    qr, qi = br, bi
    step = 1
    while step < L:
        npr, npi = mat2_mul(pr[:, step:], pi[:, step:], pr[:, :-step], pi[:, :-step])
        nqr, nqi = mat2_vec(pr[:, step:], pi[:, step:], qr[:, :-step], qi[:, :-step])
        pr = torch.cat([pr[:, :step], npr], dim=1)
        pi = torch.cat([pi[:, :step], npi], dim=1)
        qr = torch.cat([qr[:, :step], nqr + qr[:, step:]], dim=1)
        qi = torch.cat([qi[:, :step], nqi + qi[:, step:]], dim=1)
        step <<= 1
    return qr, qi


class HRRBindingScan(nn.Module):
    """
    Commutative U(1) role-filler binding control:
      b_t = K_t * V_t   (commutative complex product / Fourier-HRR binding)
      h_t = a_t * h_{t-1} + b_t
      y_t = Q_t^* * h_t (phase-conjugate unbinding)
    """

    def __init__(self, dim: int, local_kernel: int = 4):
        super().__init__()
        self.dim = dim
        self.local_pad = local_kernel - 1
        self.local_conv = nn.Conv1d(dim * 2, dim * 2, local_kernel, groups=dim * 2)
        self.proj_kvq = nn.Linear(dim * 2, dim * 6, bias=False)
        self.proj_r = nn.Linear(dim * 2, dim, bias=True)
        self.proj_theta = nn.Linear(dim * 2, dim, bias=True)
        self.out_proj = nn.Linear(dim * 2, dim * 2, bias=False)
        nn.init.constant_(self.proj_r.bias, 2.0)

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([re, im], dim=-1)
        x = self.local_conv(F.pad(x.transpose(1, 2), (self.local_pad, 0))).transpose(1, 2)

        k, v, q = self.proj_kvq(x).chunk(3, dim=-1)
        kr, ki = k.chunk(2, dim=-1)
        vr, vi = v.chunk(2, dim=-1)
        qr, qi = q.chunk(2, dim=-1)

        # Normalize role/query keys to unit magnitude so binding preserves scale
        k_inv = torch.rsqrt(kr * kr + ki * ki + 1e-6)
        q_inv = torch.rsqrt(qr * qr + qi * qi + 1e-6)
        kr, ki = kr * k_inv, ki * k_inv
        qr, qi = qr * q_inv, qi * q_inv

        br, bi = cmul(kr, ki, vr, vi)
        r = torch.sigmoid(self.proj_r(x))
        theta = math.pi * torch.tanh(self.proj_theta(x))
        ar, ai = r * torch.cos(theta), r * torch.sin(theta)

        hr, hi = complex_assoc_scan(ar.float(), ai.float(), br.float(), bi.float())
        hr, hi = hr.to(re.dtype), hi.to(im.dtype)
        # Conjugate unbinding: Q^* * h
        yr, yi = cmul(qr, -qi, hr, hi)
        return self.out_proj(torch.cat([yr, yi], dim=-1)).chunk(2, dim=-1)


class GHRRBindingScan(nn.Module):
    """
    Non-commutative GHRR-style U(2) binding & evolution scan (inspired by arXiv:2405.09689):
    Groups dim complex channels into G = dim // 2 blocks of 2-element complex vectors C^2.
      - Role operator U_t in U(2) (exact Cayley transform, non-commutative: U_A U_B != U_B U_A)
      - Optional gentle damping d_t in (0, 1] (unitary when bias -> +inf, damped otherwise)
      - State recurrence: h_t = d_t * (U_t @ h_{t-1}) + b_t  (parallel O(log L) scan)
      - Conjugate-transpose unbinding: y_t = Q_t^dag @ h_t
    """

    def __init__(self, dim: int, local_kernel: int = 4, unitary: bool = False):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("complex dim must be even for 2x2 U(2) GHRR blocks")
        self.dim = dim
        self.groups = dim // 2
        self.unitary = unitary

        self.local_pad = local_kernel - 1
        self.local_conv = nn.Conv1d(dim * 2, dim * 2, local_kernel, groups=dim * 2)
        self.proj_b = nn.Linear(dim * 2, dim * 2, bias=False)
        self.proj_u = nn.Linear(dim * 2, self.groups * 4, bias=True)
        self.proj_q = nn.Linear(dim * 2, self.groups * 4, bias=True)
        if not unitary:
            self.proj_d = nn.Linear(dim * 2, self.groups, bias=True)
            nn.init.constant_(self.proj_d.bias, 2.5)
        self.out_proj = nn.Linear(dim * 2, dim * 2, bias=False)

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = re.shape
        G = self.groups
        x = torch.cat([re, im], dim=-1)
        x = self.local_conv(F.pad(x.transpose(1, 2), (self.local_pad, 0))).transpose(1, 2)

        br, bi = self.proj_b(x).chunk(2, dim=-1)
        br = br.view(B, L, G, 2).float()
        bi = bi.view(B, L, G, 2).float()

        u_params = self.proj_u(x).view(B, L, G, 4).float()
        q_params = self.proj_q(x).view(B, L, G, 4).float()
        ur, ui = cayley_u2(u_params)
        qr, qi = cayley_u2(q_params)

        if self.unitary:
            ar, ai = ur, ui
        else:
            d = torch.sigmoid(self.proj_d(x)).float().view(B, L, G, 1, 1)
            ar, ai = d * ur, d * ui

        hr, hi = mat2_assoc_scan(ar, ai, br, bi)

        # Unbind with Q^dag: (Q^T_r - i Q^T_i) @ h
        qdr = qr.transpose(-1, -2)
        qdi = -qi.transpose(-1, -2)
        yr, yi = mat2_vec(qdr, qdi, hr, hi)
        yr = yr.to(re.dtype).reshape(B, L, D)
        yi = yi.to(im.dtype).reshape(B, L, D)
        return self.out_proj(torch.cat([yr, yi], dim=-1)).chunk(2, dim=-1)


# ---------------------------------------------------------------------------
# Track B: AKOrN-style Coupled Kuramoto Oscillators (norm-preserving, K steps)
# ---------------------------------------------------------------------------

def _project_tangent(v: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Projects force v onto the tangent space of unit sphere at z."""
    dot = (v * z).sum(dim=-1, keepdim=True)
    return v - dot * z


def _sphere_norm(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return z * torch.rsqrt((z * z).sum(dim=-1, keepdim=True) + eps)


class KuramotoWaveBlock(nn.Module):
    """
    AKOrN-style coupled vector Kuramoto oscillators on S^{osc_dim - 1}.
    Each token has n_osc oscillators evolving under:
        dz_i/dt = omega_i z_i + Pi_{T_{z_i}}(c_i + J_i(z))
    where omega_i is skew-symmetric, c_i is fixed input stimulus, and J_i(z) is
    global (or causal) multi-head coupling. Re-projection keeps ||z_i|| == 1.0 exactly.
    """

    def __init__(
        self,
        d_model: int,
        osc_dim: int = 4,
        n_heads: int = 4,
        causal: bool = False,
        step_size: float = 0.25,
        eps: float = 1e-6,
    ):
        super().__init__()
        if d_model % osc_dim != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by osc_dim ({osc_dim})")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.osc_dim = osc_dim
        self.n_osc = d_model // osc_dim
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.causal = causal
        self.eps = eps

        # Learned natural frequency skew-symmetric matrices (n_osc, osc_dim, osc_dim)
        self.omega_raw = nn.Parameter(torch.randn(self.n_osc, osc_dim, osc_dim) * 0.2)
        self.stim_proj = nn.Linear(d_model, d_model, bias=False)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.couple_out = nn.Linear(d_model, d_model, bias=False)
        self.log_step = nn.Parameter(torch.tensor(math.log(math.exp(step_size) - 1.0)))
        self.scale = 1.0 / math.sqrt(self.hd)

    def _coupling(self, z_flat: torch.Tensor, adj_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = z_flat.shape
        q, k, v = self.qkv(z_flat).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.hd).transpose(1, 2)

        # Signed cosine-like coupling allows both attractive (+, align) and repulsive (-, anti-align!)
        qn = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + self.eps)
        kn = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + self.eps)
        score = torch.matmul(qn, kn.transpose(-1, -2)) * 2.0
        if adj_mask is not None:
            m = adj_mask.unsqueeze(1)  # (B, 1, L, L) bool
            deg = m.sum(dim=-1, keepdim=True).clamp(min=1).to(score.dtype)
            w = torch.tanh(score).masked_fill(~m, 0.0) / deg.sqrt()
        elif self.causal:
            mask, counts = _causal_mask_and_counts(L, z_flat.device, None)
            w = torch.tanh(score).masked_fill(~mask, 0.0) / counts.to(score.dtype).sqrt().view(1, 1, L, 1)
        else:
            w = torch.tanh(score) / math.sqrt(float(L))
        y = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, D)
        return self.couple_out(y)

    def _omega(self) -> torch.Tensor:
        return self.omega_raw - self.omega_raw.transpose(-1, -2)

    def evolve(
        self,
        x_stim: torch.Tensor,
        K: int,
        z0: torch.Tensor | None = None,
        adj_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x_stim.shape
        c = self.stim_proj(x_stim).view(B, L, self.n_osc, self.osc_dim)
        z = _sphere_norm((x_stim if z0 is None else z0).view(B, L, self.n_osc, self.osc_dim), self.eps)
        omega = self._omega()
        eta = F.softplus(self.log_step)

        energy = torch.zeros(B, device=x_stim.device, dtype=x_stim.dtype)
        for _ in range(K):
            f = self._coupling(z.view(B, L, D), adj_mask=adj_mask).view(B, L, self.n_osc, self.osc_dim)
            rot = torch.einsum("nmk,blnk->blnm", omega, z)
            tang = _project_tangent(c + f, z)
            z = _sphere_norm(z + eta * (rot + tang), self.eps)
            energy = -(z * (c + 0.5 * f)).sum(dim=(-1, -2, -3))
        return z.view(B, L, D), energy


# ---------------------------------------------------------------------------
# Full v2 Models
# ---------------------------------------------------------------------------

class ComplexV2Block(nn.Module):
    def __init__(self, c_dim: int, mixer_type: str, n_heads: int = 4, causal: bool = True, mlp_mult: int = 1):
        super().__init__()
        self.norm1 = ComplexRMSNorm(c_dim)
        if mixer_type == "hrr":
            self.mixer: nn.Module = HRRBindingScan(c_dim)
        elif mixer_type == "ghrr":
            self.mixer = GHRRBindingScan(c_dim, unitary=False)
        elif mixer_type == "ghrr-u":
            self.mixer = GHRRBindingScan(c_dim, unitary=True)
        elif mixer_type == "phase-attn":
            self.mixer = PhaseTransportAttention(c_dim, n_heads=n_heads, causal=causal)
        else:
            raise ValueError(f"Unknown complex v2 mixer: {mixer_type}")

        self.mlp = _make_mlp(c_dim * 2, mlp_mult)
        self.norm2 = ComplexRMSNorm(c_dim) if self.mlp is not None else None

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dr, di = self.mixer(*self.norm1(re, im))
        re, im = re + dr, im + di
        if self.mlp is not None and self.norm2 is not None:
            nr, ni = self.norm2(re, im)
            fr, fi = self.mlp(torch.cat([nr, ni], dim=-1)).chunk(2, dim=-1)
            re, im = re + fr, im + fi
        return re, im


class ComplexWaveV2LM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        layout: Sequence[str],
        n_heads: int = 4,
        causal: bool = True,
        mlp_mult: int = 1,
        readout: str = "linear",
    ):
        super().__init__()
        c_dim = d_model // 2
        self.emb = ComplexEmbedding(vocab_size, c_dim)
        self.blocks = nn.ModuleList(
            [ComplexV2Block(c_dim, m, n_heads=n_heads, causal=causal, mlp_mult=mlp_mult) for m in layout]
        )
        self.norm = ComplexRMSNorm(c_dim)
        self.head = WaveReadout(c_dim, vocab_size, mode=readout)

    def forward(self, idx: torch.Tensor, **_: object) -> torch.Tensor:
        re, im = self.emb(idx)
        for blk in self.blocks:
            re, im = blk(re, im)
        re, im = self.norm(re, im)
        return self.head(re, im)


class RealSignedCosineAttention(nn.Module):
    """
    Mandatory real control for PhaseTransportAttention:
    Allows signed real cancellation w = gate(|cos|) * (cos / |cos|) in [-1, 1]
    WITHOUT 2D complex phase transport (no Im(<q, k*>) rotation).
    When k == -q, identical values cancel EXACTLY to 0 in purely real space.
    """

    def __init__(self, d_model: int, n_heads: int = 4, causal: bool = True, eps: float = 1e-6):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.causal = causal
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

        c = torch.matmul(q, k.transpose(-1, -2))
        mag = torch.sqrt(c * c + self.eps)
        sign_c = c * torch.rsqrt(c * c + self.eps)
        gate = torch.sigmoid(self.gate_scale * mag + self.gate_bias)
        if self.causal:
            mask, counts = _causal_mask_and_counts(L, x.device, None)
            gate = gate.masked_fill(~mask, 0.0)
            norm = counts.to(gate.dtype).sqrt().view(1, 1, L, 1)
        else:
            norm = math.sqrt(float(L))
        w = (gate / norm) * sign_c
        y = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(y)


class RealV2Block(nn.Module):
    def __init__(self, d_model: int, mixer_type: str, n_heads: int = 4, causal: bool = True, mlp_mult: int = 1):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        if mixer_type == "mix":
            self.mixer: nn.Module = RealMixedScan(d_model)
        elif mixer_type == "softmax":
            self.mixer = _BiOrCausalRoPEAttention(d_model, n_heads=n_heads, causal=causal)
        elif mixer_type == "sigmoid":
            self.mixer = _BiOrCausalCosineSigmoidAttention(d_model, n_heads=n_heads, causal=causal)
        elif mixer_type == "signed-cos":
            self.mixer = RealSignedCosineAttention(d_model, n_heads=n_heads, causal=causal)
        else:
            raise ValueError(f"Unknown real v2 mixer: {mixer_type}")
        self.mlp = _make_mlp(d_model, mlp_mult)
        self.norm2 = RMSNorm(d_model) if self.mlp is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        if self.mlp is not None and self.norm2 is not None:
            x = x + self.mlp(self.norm2(x))
        return x


class _BiOrCausalRoPEAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, causal: bool = True):
        super().__init__()
        self.causal = causal
        self.inner = CausalRoPEAttention(d_model, n_heads=n_heads)

    def forward(self, x: torch.Tensor, adj_mask: torch.Tensor | None = None) -> torch.Tensor:
        if adj_mask is None and self.causal:
            return self.inner(x)
        B, L, D = x.shape
        q, k, v = self.inner.qkv(x).chunk(3, dim=-1)
        nh, hd = self.inner.n_heads, self.inner.hd
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        if adj_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=adj_mask.unsqueeze(1))
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.inner.out_proj(y.transpose(1, 2).contiguous().view(B, L, D))


class _BiOrCausalCosineSigmoidAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, causal: bool = True):
        super().__init__()
        self.causal = causal
        self.inner = RealCosineSigmoidAttention(d_model, n_heads=n_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal:
            return self.inner(x)
        B, L, D = x.shape
        q, k, v = self.inner.qkv(x).chunk(3, dim=-1)
        nh, hd = self.inner.n_heads, self.inner.hd
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + self.inner.eps)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + self.inner.eps)
        score = torch.matmul(q, k.transpose(-1, -2))
        gate = torch.sigmoid(self.inner.gate_scale * score + self.inner.gate_bias)
        w = gate / math.sqrt(float(L))
        y = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, D)
        return self.inner.out_proj(y)


class RealV2LM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        layout: Sequence[str],
        n_heads: int = 4,
        causal: bool = True,
        mlp_mult: int = 1,
    ):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [RealV2Block(d_model, m, n_heads=n_heads, causal=causal, mlp_mult=mlp_mult) for m in layout]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, **_: object) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


class LoopedRealTransformer(nn.Module):
    """Mandatory Track B control: weight-tied real attention block looped K times."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int = 4,
        causal: bool = False,
        mlp_mult: int = 1,
        default_K: int = 4,
    ):
        super().__init__()
        self.default_K = default_K
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 256, d_model) * 0.02)
        self.block = RealV2Block(d_model, "softmax", n_heads=n_heads, causal=causal, mlp_mult=mlp_mult)
        self.inj = nn.Linear(d_model * 2, d_model, bias=False)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, K: int | None = None, adj_mask: torch.Tensor | None = None) -> torch.Tensor:
        steps = self.default_K if K is None else K
        x0 = self.emb(idx)
        if adj_mask is None and not self.block.mixer.causal and idx.shape[1] <= self.pos_emb.shape[1]:
            x0 = x0 + self.pos_emb[:, : idx.shape[1]]
        x = x0
        for _ in range(steps):
            h = self.inj(torch.cat([x, x0], dim=-1))
            if isinstance(self.block.mixer, _BiOrCausalRoPEAttention) and adj_mask is not None:
                h = h + self.block.mixer(self.block.norm1(h), adj_mask=adj_mask)
                if self.block.mlp is not None and self.block.norm2 is not None:
                    h = h + self.block.mlp(self.block.norm2(h))
                x = h
            else:
                x = self.block(h)
        return self.head(self.norm(x))


class KuramotoWaveLM(nn.Module):
    """Track B model: AKOrN-style coupled oscillators iterated K steps at train/test time."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int = 4,
        osc_dim: int = 4,
        causal: bool = False,
        mlp_mult: int = 1,
        default_K: int = 4,
    ):
        super().__init__()
        self.default_K = default_K
        self.causal = causal
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 256, d_model) * 0.02)
        self.kuramoto = KuramotoWaveBlock(d_model, osc_dim=osc_dim, n_heads=n_heads, causal=causal)
        self.mlp = _make_mlp(d_model, mlp_mult)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.last_energy: torch.Tensor | None = None

    def forward(
        self,
        idx: torch.Tensor,
        K: int | None = None,
        z0: torch.Tensor | None = None,
        adj_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        steps = self.default_K if K is None else K
        x0 = self.emb(idx)
        if adj_mask is None and not self.causal and idx.shape[1] <= self.pos_emb.shape[1]:
            x0 = x0 + self.pos_emb[:, : idx.shape[1]]
        z, energy = self.kuramoto.evolve(x0, K=steps, z0=z0, adj_mask=adj_mask)
        self.last_energy = energy
        if self.mlp is not None:
            z = z + self.mlp(self.norm(z))
        return self.head(self.norm(z))


class UnifiedWaveV2LM(nn.Module):
    """Track C preview: GHRR non-commutative binding + PhaseTransport + Kuramoto settling."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int = 4,
        causal: bool = True,
        mlp_mult: int = 1,
        readout: str = "hybrid",
        default_K: int = 4,
    ):
        super().__init__()
        c_dim = d_model // 2
        self.default_K = default_K
        self.emb = ComplexEmbedding(vocab_size, c_dim)
        self.bind = ComplexV2Block(c_dim, "ghrr", n_heads=n_heads, causal=causal, mlp_mult=0)
        self.interfere = ComplexV2Block(c_dim, "phase-attn", n_heads=n_heads, causal=causal, mlp_mult=0)
        self.kuramoto = KuramotoWaveBlock(d_model, osc_dim=4, n_heads=n_heads, causal=causal)
        self.mlp = _make_mlp(d_model, mlp_mult)
        self.norm = ComplexRMSNorm(c_dim)
        self.head = WaveReadout(c_dim, vocab_size, mode=readout)
        self.last_energy: torch.Tensor | None = None

    def forward(self, idx: torch.Tensor, K: int | None = None) -> torch.Tensor:
        steps = self.default_K if K is None else K
        re, im = self.emb(idx)
        re, im = self.bind(re, im)
        re, im = self.interfere(re, im)
        x_stim = torch.cat([re, im], dim=-1)
        z, energy = self.kuramoto.evolve(x_stim, K=steps)
        self.last_energy = energy
        if self.mlp is not None:
            z = z + self.mlp(z)
        zr, zi = z.chunk(2, dim=-1)
        zr, zi = self.norm(zr, zi)
        return self.head(zr, zi)


# ---------------------------------------------------------------------------
# Model Registry & Factory
# ---------------------------------------------------------------------------

TRACK_A_MODELS = [
    "transformer",
    "real-mix+softmax",
    "real-mix+sigmoid",
    "track-a-hrr",
    "track-a-ghrr",
    "track-a-phase",
]

TRACK_B_MODELS = [
    "looped-transformer",
    "track-b-kuramoto",
    "track-c-unified",
]

ALL_V2_MODELS = TRACK_A_MODELS + TRACK_B_MODELS


def _hybrid_layout(rec: str, attn: str, n_layers: int) -> list[str]:
    return [attn if (i + 1) % 4 == 0 else rec for i in range(n_layers)]


def build_v2_model(
    name: str,
    vocab_size: int,
    d_model: int = 64,
    n_layers: int = 4,
    n_heads: int = 4,
    causal: bool = True,
    mlp_mult: int = 1,
    readout: str = "linear",
    default_K: int = 4,
) -> nn.Module:
    if name == "transformer":
        return RealV2LM(vocab_size, d_model, ["softmax"] * n_layers, n_heads, causal, mlp_mult)
    if name == "real-mix+softmax":
        return RealV2LM(vocab_size, d_model, _hybrid_layout("mix", "softmax", n_layers), n_heads, causal, mlp_mult)
    if name == "real-mix+sigmoid":
        return RealV2LM(vocab_size, d_model, _hybrid_layout("mix", "sigmoid", n_layers), n_heads, causal, mlp_mult)
    if name == "real-signed-cos":
        return RealV2LM(vocab_size, d_model, ["signed-cos"] * n_layers, n_heads, causal, mlp_mult)
    if name == "track-a-hrr":
        return ComplexWaveV2LM(vocab_size, d_model, _hybrid_layout("hrr", "phase-attn", n_layers), n_heads, causal, mlp_mult, readout)
    if name == "track-a-ghrr":
        return ComplexWaveV2LM(vocab_size, d_model, _hybrid_layout("ghrr", "phase-attn", n_layers), n_heads, causal, mlp_mult, readout)
    if name == "track-a-ghrr-u":
        return ComplexWaveV2LM(vocab_size, d_model, _hybrid_layout("ghrr-u", "phase-attn", n_layers), n_heads, causal, mlp_mult, readout)
    if name == "track-a-phase":
        return ComplexWaveV2LM(vocab_size, d_model, ["phase-attn"] * n_layers, n_heads, causal, mlp_mult, readout)
    if name == "looped-transformer":
        return LoopedRealTransformer(vocab_size, d_model, n_heads, causal, mlp_mult, default_K)
    if name == "track-b-kuramoto":
        return KuramotoWaveLM(vocab_size, d_model, n_heads, osc_dim=4, causal=causal, mlp_mult=mlp_mult, default_K=default_K)
    if name == "track-c-unified":
        return UnifiedWaveV2LM(vocab_size, d_model, n_heads, causal, mlp_mult, readout=readout if readout != "linear" else "hybrid", default_K=default_K)
    raise ValueError(f"Unknown v2 model name: {name}")


__all__ = [
    "TRACK_A_MODELS",
    "TRACK_B_MODELS",
    "ALL_V2_MODELS",
    "PhaseTransportAttention",
    "HRRBindingScan",
    "GHRRBindingScan",
    "KuramotoWaveBlock",
    "LoopedRealTransformer",
    "KuramotoWaveLM",
    "UnifiedWaveV2LM",
    "cayley_u2",
    "build_v2_model",
    "count_parameters",
]
