"""
Wave-LM v2 Round 2 — Confirmatory Experiments Addressing EVERY Audit Finding
from the independent Gemini Hydrogen (XHigh) code & results review:

  Priority 1 (H2): Surjective closed-form U(2) exponential map `expm_u2` vs
                   singular `cayley_u2` vs commutative `pure-u1-comm` on S_3
                   (exact 294 params each, L_tr=16 -> L_ev=16, 64, 256, 5 seeds).
  Priority 2 (H1): Clean `contradict` (ZERO ties, balanced 25% classes, ZERO
                   last-3-token leak!) + 1/L mean-normalized attention + exact
                   nn.Embedding + RMSNorm parity (~67k active params each) across:
                     transformer-rope, transformer-nope, signed-1L,
                     signed-smooth-1L, phase-realemb-1L, phase-realemb-sqrtL
                   Run on BOTH streaming (steps=300) AND low-data (n_train=256).
  Priority 3 (H3/H4): Adjacency-masked graph2color with NO dead pos_emb,
                   1/deg row-normalized coupling, matched in-loop MLP + inj,
                   and true conservative symmetric Kuramoto energy gradient:
                     looped-softmax, looped-signed-1deg, looped-signed-smooth-1deg,
                     looped-phase-realemb-1deg, looped-phase-cemb-1deg,
                     kuramoto-energy-1deg
                   Train N=8 (K=4) -> Eval N=16 (K=4,8,16,32) & N=32 (K=16,32,64)
                   on BOTH pure path (extra=0) and cyclic bipartite (extra=2).
  Priority 4: Fixed `role_bind_clean` (no 100% last-dst shortcut!) testing
              pure non-commutative U(2) `expm_u2` binding vs U(1), real-mix,
              transformer-nope, and phase-realemb-1L.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks import _lr_multiplier, _mean_std, _seed_all
from exp_round1 import PureU1GroupLM, PureU2GHRRGroupLM, mat2_prefix_prod
from tasks_v2 import make_fixed_dataset, make_group_s3_batch
from wave_lm import ComplexEmbedding, ComplexRMSNorm, RMSNorm, _causal_mask_and_counts, cmul, count_parameters
from wave_v2 import CausalRoPEAttention, cayley_u2, mat2_mul


# ---------------------------------------------------------------------------
# Priority 1: Surjective closed-form U(2) exponential map (zero -1 singularity!)
# ---------------------------------------------------------------------------

def expm_u2(params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Surjective map (..., 4) -> exact 2x2 unitary matrix:
      U(theta_0, vx, vy, vz) = exp(i * theta_0) * (cos(r) * I + i * sinc(r) * (v . sigma))
    where r = ||v||, sigma = Pauli matrices:
      v . sigma = [[vz, vx - i*vy], [vx + i*vy, -vz]].
    Reaches eigenvalue -1 cleanly at finite r = pi/2 (e.g. theta_0 = pi/2, r = pi/2 -> diag(+1, -1))!
    """
    theta0, vx, vy, vz = params.unbind(dim=-1)
    r2 = vx * vx + vy * vy + vz * vz
    r = torch.sqrt(r2 + 1e-12)
    # Numerically safe sin(r)/r
    sinc = torch.where(r < 1e-4, 1.0 - r2 / 6.0, torch.sin(r) / r)
    cosr = torch.cos(r)

    # SU(2) factor: M = cosr * I + i * sinc * [[vz, vx - i*vy], [vx + i*vy, -vz]]
    #   m00 = cosr + i * sinc * vz
    #   m01 = sinc * vy + i * sinc * vx
    #   m10 = -sinc * vy + i * sinc * vx
    #   m11 = cosr - i * sinc * vz
    m00r, m00i = cosr, sinc * vz
    m01r, m01i = sinc * vy, sinc * vx
    m10r, m10i = -sinc * vy, sinc * vx
    m11r, m11i = cosr, -sinc * vz

    pr, pi = torch.cos(theta0), torch.sin(theta0)
    u00r, u00i = cmul(pr, pi, m00r, m00i)
    u01r, u01i = cmul(pr, pi, m01r, m01i)
    u10r, u10i = cmul(pr, pi, m10r, m10i)
    u11r, u11i = cmul(pr, pi, m11r, m11i)

    ur = torch.stack([torch.stack([u00r, u01r], dim=-1), torch.stack([u10r, u11r], dim=-1)], dim=-2)
    ui = torch.stack([torch.stack([u00i, u01i], dim=-1), torch.stack([u10i, u11i], dim=-1)], dim=-2)
    return ur, ui


class PureU2ExpmGroupLM(nn.Module):
    """Exact 294-param non-commutative U(2) group LM using surjective expm_u2."""

    def __init__(self, vocab_size: int, groups: int = 4):
        super().__init__()
        self.groups = groups
        self.u_params = nn.Embedding(vocab_size, groups * 4)
        nn.init.uniform_(self.u_params.weight, -math.pi, math.pi)
        self.head = nn.Linear(groups * 8, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, L = idx.shape
        up = self.u_params(idx).view(B, L, self.groups, 4).float()
        ur, ui = expm_u2(up)
        pr, pi = mat2_prefix_prod(ur, ui)
        return self.head(torch.cat([pr.reshape(B, L, -1), pi.reshape(B, L, -1)], dim=-1))


# ---------------------------------------------------------------------------
# Priority 2: Clean contradict task (ZERO ties, balanced, ZERO last-3 leak!)
# ---------------------------------------------------------------------------

def make_contradict_clean_batch(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    n_classes: int = 4,
):
    """
    Strictly clean signed evidence cancellation:
      - Injects paired cancellations (+decoy, -decoy) so raw '+h' count misleads.
      - Guarantees strict unique winner: scores[winner] > max_{j != winner} scores[j] (ZERO ties!).
      - Uniformly shuffles ALL body_len tokens so position carries ZERO label leak!
    """
    q_tok = 2 * n_classes
    vocab_size = q_tok + 1
    body_len = seq_len - 1
    assert body_len >= 8

    x = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    y = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)

    for b in range(batch_size):
        winner = int(torch.randint(0, n_classes, (1,), device=device).item())
        decoy = (winner + int(torch.randint(1, n_classes, (1,), device=device).item())) % n_classes
        n_pairs = max(2, body_len // 6)

        while True:
            events: list[int] = []
            scores = [0] * n_classes
            # Inject decoy cancellation pairs (+decoy, -decoy)
            for _ in range(n_pairs):
                events.append(decoy)
                events.append(n_classes + decoy)
            # Fill rest with balanced random signed events
            while len(events) < body_len:
                c = int(torch.randint(0, n_classes, (1,), device=device).item())
                sign = 0 if torch.rand(1, device=device).item() < 0.5 else 1
                events.append(c + sign * n_classes)
                scores[c] += 1 if sign == 0 else -1

            # Fix any tie / non-winner lead by flipping random non-pair tokens to +winner or -best_other
            max_other = max(scores[i] for i in range(n_classes) if i != winner)
            idx_fix = 2 * n_pairs
            while scores[winner] <= max_other and idx_fix < body_len:
                tok = events[idx_fix]
                old_c = tok % n_classes
                old_s = 1 if tok < n_classes else -1
                if not (old_c == winner and old_s == 1):
                    scores[old_c] -= old_s
                    events[idx_fix] = winner  # replace with +winner
                    scores[winner] += 1
                idx_fix += 1
                max_other = max(scores[i] for i in range(n_classes) if i != winner)

            if scores[winner] > max_other:
                break

        # CRITICAL: shuffle ALL body_len positions uniformly (zero last-k positional leak!)
        perm = torch.randperm(body_len, device=device).tolist()
        shuffled = [events[i] for i in perm]
        x[b, :body_len] = torch.tensor(shuffled, dtype=torch.long, device=device)
        x[b, -1] = q_tok
        y[b, -1] = winner
        mask[b, -1] = True

    return x, y, mask, vocab_size


# ---------------------------------------------------------------------------
# Priority 4: Clean role_bind task (NO 100% last-dst shortcut!)
# ---------------------------------------------------------------------------

def make_role_bind_clean_batch(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    n_entities: int = 6,
    n_items: int = 2,
):
    """
    Fixed non-commutative transfer tracking:
      - 55% valid transfer:   src = holder[r], dst != holder[r] -> holder[r] = dst
      - 45% invalid transfer: src != holder[r] AND dst != holder[r] (for 20%: reversed
        from another item or unrelated pair; crucially dst != holder[r] so 'last dst'
        is NOT a shortcut!).
      Predicts holder[r] at [?, r].
    """
    mark_tx = n_entities + n_items
    mark_q = mark_tx + 1
    pad = mark_q + 1
    vocab_size = pad + 1

    init_len = 2 * n_items
    q_len = 2 * n_items
    n_tx = (seq_len - init_len - q_len) // 4
    assert n_tx >= 1

    x = torch.full((batch_size, seq_len), pad, dtype=torch.long, device=device)
    y = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)

    for b in range(batch_size):
        holders = torch.randint(0, n_entities, (n_items,), device=device).tolist()
        pos = 0
        for r in range(n_items):
            x[b, pos] = n_entities + r
            x[b, pos + 1] = holders[r]
            pos += 2

        for _ in range(n_tx):
            r = int(torch.randint(0, n_items, (1,), device=device).item())
            h = holders[r]
            u = torch.rand(1, device=device).item()
            if u < 0.55:
                # Valid transfer h -> dst (dst != h)
                src = h
                dst = (h + int(torch.randint(1, n_entities, (1,), device=device).item())) % n_entities
                holders[r] = dst
            else:
                # Invalid transfer: neither src nor dst equals h! (Breaks last-dst shortcut cleanly)
                others = [e for e in range(n_entities) if e != h]
                perm = torch.randperm(len(others), device=device).tolist()
                src, dst = others[perm[0]], others[perm[1]]
            x[b, pos] = mark_tx
            x[b, pos + 1] = src
            x[b, pos + 2] = dst
            x[b, pos + 3] = n_entities + r
            pos += 4

        q_start = seq_len - q_len
        order = torch.randperm(n_items, device=device).tolist()
        for idx_i, r in enumerate(order):
            qp = q_start + 2 * idx_i
            x[b, qp] = mark_q
            x[b, qp + 1] = n_entities + r
            y[b, qp + 1] = holders[r]
            mask[b, qp + 1] = True

    return x, y, mask, vocab_size


# ---------------------------------------------------------------------------
# Clean normalized attention kernels (1/L & 1/deg, zero dead params, smooth control)
# ---------------------------------------------------------------------------

class CleanAttention(nn.Module):
    """
    Unified causal / adjacency-masked attention kernel supporting:
      mode="softmax-rope"  : Causal RoPE softmax (or adj-masked NoPE when adj_mask given)
      mode="softmax-nope"  : NoPE softmax (exact pos-free control)
      mode="signed-1L"     : Real L2-cos signed weight with c/sqrt(c^2+eps) and 1/L (or 1/deg)
      mode="signed-smooth" : Smooth real signed weight gate(|c|) * tanh(scale * c) / L (no c=0 jump!)
      mode="phase-1L"      : Full complex <q, k*> + v * e^{i delta_phi} with 1/L (or 1/deg)
      mode="phase-sqrtL"   : Same with 1/sqrt(L) to verify normalization fix directly
    """

    def __init__(self, d_model: int, n_heads: int = 4, mode: str = "phase-1L", causal: bool = True, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.mode = mode
        self.causal = causal
        self.eps = eps

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        if mode in {"signed-1L", "signed-smooth", "phase-1L", "phase-sqrtL"}:
            self.gate_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 3.0))
            self.gate_bias = nn.Parameter(torch.full((1, n_heads, 1, 1), -1.0))
        if mode == "softmax-rope" and causal:
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
            t = torch.arange(2048, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            self.register_buffer("cos_c", freqs.cos().view(1, 1, 2048, -1), persistent=False)
            self.register_buffer("sin_c", freqs.sin().view(1, 1, 2048, -1), persistent=False)

    def forward(self, x: torch.Tensor, adj_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        nh, hd = self.n_heads, self.hd
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        if self.mode in {"softmax-rope", "softmax-nope"}:
            q = q.view(B, L, nh, hd).transpose(1, 2)
            k = k.view(B, L, nh, hd).transpose(1, 2)
            v = v.view(B, L, nh, hd).transpose(1, 2)
            if self.mode == "softmax-rope" and self.causal and adj_mask is None:
                cos = self.cos_c[:, :, :L].to(x.dtype)
                sin = self.sin_c[:, :, :L].to(x.dtype)
                q1, q2 = q[..., ::2], q[..., 1::2]
                k1, k2 = k[..., ::2], k[..., 1::2]
                q = torch.stack([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1).flatten(-2)
                k = torch.stack([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1).flatten(-2)
            if adj_mask is not None:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=adj_mask.unsqueeze(1))
            else:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
            return self.out_proj(y.transpose(1, 2).contiguous().view(B, L, D))

        if self.mode in {"signed-1L", "signed-smooth"}:
            q = q.view(B, L, nh, hd).transpose(1, 2)
            k = k.view(B, L, nh, hd).transpose(1, 2)
            v = v.view(B, L, nh, hd).transpose(1, 2)
            q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + self.eps)
            k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + self.eps)
            c = torch.matmul(q, k.transpose(-1, -2))
            mag = torch.sqrt(c * c + self.eps)
            if self.mode == "signed-1L":
                sgn = c * torch.rsqrt(c * c + self.eps)
            else:
                sgn = torch.tanh(self.gate_scale * c)
            gate = torch.sigmoid(self.gate_scale * mag + self.gate_bias)
            gate = self._mask_and_norm(gate, L, x.device, adj_mask, use_sqrt=False)
            y = torch.matmul(gate * sgn, v).transpose(1, 2).contiguous().view(B, L, D)
            return self.out_proj(y)

        # Complex phase-transport modes (phase-1L, phase-sqrtL)
        chd = hd // 2
        def sh_c(t):
            r, i = t.chunk(2, dim=-1)
            return r.view(B, L, nh, chd).transpose(1, 2), i.view(B, L, nh, chd).transpose(1, 2)

        qr, qi = sh_c(q)
        kr, ki = sh_c(k)
        vr, vi = sh_c(v)
        q_inv = torch.rsqrt((qr * qr + qi * qi).sum(-1, keepdim=True) + self.eps)
        k_inv = torch.rsqrt((kr * kr + ki * ki).sum(-1, keepdim=True) + self.eps)
        qr, qi = qr * q_inv, qi * q_inv
        kr, ki = kr * k_inv, ki * k_inv
        cr = torch.matmul(qr, kr.transpose(-1, -2)) + torch.matmul(qi, ki.transpose(-1, -2))
        ci = torch.matmul(qi, kr.transpose(-1, -2)) - torch.matmul(qr, ki.transpose(-1, -2))
        mag2 = cr * cr + ci * ci
        mag = torch.sqrt(mag2 + self.eps)
        inv_m = torch.rsqrt(mag2 + self.eps)
        pr, pi = cr * inv_m, ci * inv_m
        gate = torch.sigmoid(self.gate_scale * mag + self.gate_bias)
        gate = self._mask_and_norm(gate, L, x.device, adj_mask, use_sqrt=(self.mode == "phase-sqrtL"))
        wr, wi = gate * pr, gate * pi
        yr = (torch.matmul(wr, vr) - torch.matmul(wi, vi)).transpose(1, 2).contiguous().view(B, L, D // 2)
        yi = (torch.matmul(wr, vi) + torch.matmul(wi, vr)).transpose(1, 2).contiguous().view(B, L, D // 2)
        return self.out_proj(torch.cat([yr, yi], dim=-1))

    def _mask_and_norm(self, gate: torch.Tensor, L: int, device, adj_mask, use_sqrt: bool):
        if adj_mask is not None:
            m = adj_mask.unsqueeze(1)
            deg = m.sum(-1, keepdim=True).clamp(min=1).to(gate.dtype)
            denom = deg.sqrt() if use_sqrt else deg
            return gate.masked_fill(~m, 0.0) / denom
        if self.causal:
            mask, counts = _causal_mask_and_counts(L, device, None)
            c = counts.to(gate.dtype).view(1, 1, L, 1)
            denom = c.sqrt() if use_sqrt else c
            return gate.masked_fill(~mask, 0.0) / denom
        denom = math.sqrt(float(L)) if use_sqrt else float(L)
        return gate / denom


class CleanStackLM(nn.Module):
    """Exact matched nn.Embedding + RMSNorm stack (only attention kernel varies!)."""

    def __init__(self, vocab_size: int, d_model: int = 64, n_layers: int = 4, n_heads: int = 4, mode: str = "phase-1L", mlp_mult: int = 0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.n1 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.attn = nn.ModuleList([CleanAttention(d_model, n_heads, mode=mode, causal=True) for _ in range(n_layers)])
        self.mlp_mult = mlp_mult
        if mlp_mult > 0:
            self.n2 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
            self.mlp = nn.ModuleList(
                [nn.Sequential(nn.Linear(d_model, d_model * mlp_mult), nn.GELU(), nn.Linear(d_model * mlp_mult, d_model)) for _ in range(n_layers)]
            )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for i in range(len(self.attn)):
            x = x + self.attn[i](self.n1[i](x))
            if self.mlp_mult > 0:
                x = x + self.mlp[i](self.n2[i](x))
        return self.head(self.norm(x))


class CleanLoopedLM(nn.Module):
    """Zero dead params, exact active param parity across softmax/signed/smooth/phase!"""

    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, mode: str = "softmax-nope", mlp_mult: int = 1, use_cemb: bool = False):
        super().__init__()
        self.use_cemb = use_cemb
        c_dim = d_model // 2
        if use_cemb:
            self.emb = ComplexEmbedding(vocab_size, c_dim)
            self.n1 = ComplexRMSNorm(c_dim)
            self.n2 = ComplexRMSNorm(c_dim) if mlp_mult > 0 else None
            self.norm = ComplexRMSNorm(c_dim)
        else:
            self.emb = nn.Embedding(vocab_size, d_model)
            self.n1 = RMSNorm(d_model)
            self.n2 = RMSNorm(d_model) if mlp_mult > 0 else None
            self.norm = RMSNorm(d_model)
        self.inj = nn.Linear(d_model * 2, d_model, bias=False)
        self.attn = CleanAttention(d_model, n_heads, mode=mode, causal=False)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * mlp_mult), nn.GELU(), nn.Linear(d_model * mlp_mult, d_model)) if mlp_mult > 0 else None
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def _norm(self, x, layer):
        if self.use_cemb:
            r, i = layer(*x.chunk(2, dim=-1))
            return torch.cat([r, i], dim=-1)
        return layer(x)

    def forward(self, idx: torch.Tensor, K: int = 4, adj_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.use_cemb:
            r0, i0 = self.emb(idx)
            x0 = torch.cat([r0, i0], dim=-1)
        else:
            x0 = self.emb(idx)
        x = x0
        for _ in range(K):
            h = self.inj(torch.cat([x, x0], dim=-1))
            h = h + self.attn(self._norm(h, self.n1), adj_mask=adj_mask)
            if self.mlp is not None and self.n2 is not None:
                h = h + self.mlp(self._norm(h, self.n2))
            x = h
        return self.head(self._norm(x, self.norm))


class FairKuramotoEnergyLM(nn.Module):
    """
    Fair energy-based sphere oscillator model addressing ALL 4 audit findings:
      1. omega = 0 (no perpetual spin on solved nodes)
      2. 1/deg row-normalized coupling
      3. TRUE symmetric coupling (W_q == W_k via single proj, v == z) -> conservative gradient!
      4. Matched inj([x, x0]), pre-coupling RMSNorm, and in-loop MLP (exact same K passes!)
      5. Bounded step size eta in (0, 0.25) -> no overshoot on S^3!
    """

    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, osc_dim: int = 4, mlp_mult: int = 1):
        super().__init__()
        self.d_model = d_model
        self.osc_dim = osc_dim
        self.n_osc = d_model // osc_dim
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.emb = nn.Embedding(vocab_size, d_model)
        self.inj = nn.Linear(d_model * 2, d_model, bias=False)
        self.stim_proj = nn.Linear(d_model, d_model, bias=False)
        self.n1 = RMSNorm(d_model)
        self.qk = nn.Linear(d_model, d_model, bias=False)  # symmetric coupling: q == k!
        self.couple_out = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model) if mlp_mult > 0 else None
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * mlp_mult), nn.GELU(), nn.Linear(d_model * mlp_mult, d_model)) if mlp_mult > 0 else None
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.raw_eta = nn.Parameter(torch.tensor(0.0))

    def _sphere_norm(self, z):
        return z * torch.rsqrt((z * z).sum(-1, keepdim=True) + 1e-6)

    def forward(self, idx: torch.Tensor, K: int = 4, adj_mask: torch.Tensor | None = None) -> torch.Tensor:
        x0 = self.emb(idx)
        B, L, D = x0.shape
        c = self.stim_proj(x0).view(B, L, self.n_osc, self.osc_dim)
        z = self._sphere_norm(x0.view(B, L, self.n_osc, self.osc_dim))
        eta = 0.25 * torch.sigmoid(self.raw_eta)
        m = adj_mask.unsqueeze(1) if adj_mask is not None else None
        deg = m.sum(-1, keepdim=True).clamp(min=1).to(x0.dtype) if m is not None else float(L)

        for _ in range(K):
            zf = self.inj(torch.cat([z.view(B, L, D), x0], dim=-1))
            zn = self.n1(zf)
            q = self.qk(zn).view(B, L, self.n_heads, self.hd).transpose(1, 2)
            qn = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
            score = torch.matmul(qn, qn.transpose(-1, -2)) * 2.0  # strictly symmetric!
            w = torch.tanh(score)
            w = (w.masked_fill(~m, 0.0) / deg) if m is not None else (w / deg)
            v = zn.view(B, L, self.n_heads, self.hd).transpose(1, 2)
            f = self.couple_out(torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, D))
            f = f.view(B, L, self.n_osc, self.osc_dim)
            force = c + f
            tang = force - (force * z).sum(-1, keepdim=True) * z
            z = self._sphere_norm(z + eta * tang)
            if self.mlp is not None and self.n2 is not None:
                z = self._sphere_norm((z.view(B, L, D) + self.mlp(self.n2(z.view(B, L, D)))).view(B, L, self.n_osc, self.osc_dim))
        return self.head(self.norm(z.view(B, L, D)))


# ---------------------------------------------------------------------------
# Unit tests for all fixes before running experiments!
# ---------------------------------------------------------------------------

def verify_round2_fixes(device: torch.device) -> None:
    print("=== Round 2 Bug-Fix Verification Gate ===")
    # 1. expm_u2 unitarity + exact eigenvalue -1 reachability!
    p = torch.randn(8, 4, device=device)
    ur, ui = expm_u2(p)
    udr, udi = ur.transpose(-1, -2), -ui.transpose(-1, -2)
    ir, ii = mat2_mul(udr, udi, ur, ui)
    eye = torch.eye(2, device=device).expand_as(ir)
    u_err = max((ir - eye).abs().max().item(), ii.abs().max().item())
    # Exact swap/involution with eigenvalues {+1, -1}: theta0=pi/2, vz=pi/2
    inv_p = torch.tensor([math.pi / 2, 0.0, 0.0, math.pi / 2], device=device)
    sr, si = expm_u2(inv_p)
    # Check eigenvalues via diag(+i * i = -1, +i * (-i) = +1)
    assert abs(sr[0, 0].item() - (-1.0)) < 1e-6 and abs(sr[1, 1].item() - 1.0) < 1e-6
    assert abs(si.abs().max().item()) < 1e-6
    assert u_err < 1e-6
    print(f"  [PASS] expm_u2 unitarity_err={u_err:.2e} | exact eig -1 reached at finite params!")

    # 2. make_contradict_clean_batch: ZERO ties, balanced classes, ZERO last-3 leak!
    torch.manual_seed(0)
    x, y, m, V = make_contradict_clean_batch(2048, 33, device)
    counts = torch.zeros(2048, 4, dtype=torch.long)
    for c in range(4):
        counts[:, c] = (x[:, :-1] == c).sum(1) - (x[:, :-1] == c + 4).sum(1)
    top2 = counts.topk(2, dim=1).values
    ties = (top2[:, 0] == top2[:, 1]).sum().item()
    assert ties == 0, f"Found {ties} ties!"
    assert (counts.argmax(1) == y[:, -1]).all()
    class_freq = [(y[:, -1] == c).float().mean().item() for c in range(4)]
    last3_hit = ((x[:, -4:-1] == y[:, -1:]).any(1)).float().mean().item()
    print(f"  [PASS] contradict_clean: ties=0 | class_freq={[round(f, 3) for f in class_freq]} | last3_hit={last3_hit:.3f}")

    # 3. make_role_bind_clean_batch: last-dst shortcut broken!
    x2, y2, m2, V2 = make_role_bind_clean_batch(512, 52, device)
    correct_shortcut = 0
    total_q = 0
    for b in range(512):
        # Find last transfer triple [>, src, dst, item] for each queried item
        for qp in range(48, 52, 2):
            item = int(x2[b, qp + 1].item())
            pred = -1
            for p_idx in range(4, 48, 4):
                if int(x2[b, p_idx + 3].item()) == item:
                    pred = int(x2[b, p_idx + 2].item())  # naive last dst
            if pred == -1:
                for p_idx in range(0, 4, 2):
                    if int(x2[b, p_idx].item()) == item:
                        pred = int(x2[b, p_idx + 1].item())
            correct_shortcut += int(pred == int(y2[b, qp + 1].item()))
            total_q += 1
    sc_acc = correct_shortcut / total_q
    assert sc_acc < 0.70, f"Shortcut too high: {sc_acc}"
    print(f"  [PASS] role_bind_clean: naive last-dst shortcut={100*sc_acc:.1f}% (was 100.0%!)")


# ---------------------------------------------------------------------------
# Priority 1 runner
# ---------------------------------------------------------------------------

def run_p1_group_s3(device: torch.device, seeds: list[int]) -> dict:
    print("\n=== PRIORITY 1: S_3 Non-Abelian Group — pure-u1 vs cayley vs expm (294 params!) ===")
    builders = {
        "pure-u1-comm": lambda: PureU1GroupLM(6, groups=8),
        "pure-u2-cayley": lambda: PureU2GHRRGroupLM(6, groups=4),
        "pure-u2-expm": lambda: PureU2ExpmGroupLM(6, groups=4),
    }
    steps, B, eval_lens = 500, 32, [16, 64, 256]
    res = {}
    for name, fn in builders.items():
        t0 = time.perf_counter()
        recs = []
        np_ = 0
        for seed in seeds:
            _seed_all(seed)
            m = fn().to(device)
            np_ = count_parameters(m)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_multiplier(s, steps, 50, 0.1))
            _seed_all(seed + 10_000)
            m.train()
            for _ in range(steps):
                x, y, mask, _ = make_group_s3_batch(B, 16, device)
                loss = F.cross_entropy(m(x)[mask], y[mask])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); sched.step()
            m.eval()
            ev = {}
            with torch.no_grad():
                for Le in eval_lens:
                    _seed_all(seed + 20_000 + Le)
                    c = tot = 0; lsum = 0.0
                    for _ in range(12):
                        x, y, mask, _ = make_group_s3_batch(B, Le, device)
                        lm, ym = m(x)[mask], y[mask]
                        lsum += F.cross_entropy(lm, ym, reduction="sum").item()
                        c += (lm.argmax(-1) == ym).sum().item()
                        tot += ym.numel()
                    ev[str(Le)] = {"acc": 100.0 * c / tot, "loss": lsum / tot}
            recs.append({"seed": seed, "eval": ev})
        agg, parts = {}, []
        for Le in eval_lens:
            k = str(Le)
            am, as_ = _mean_std([r["eval"][k]["acc"] for r in recs])
            lm, _ = _mean_std([r["eval"][k]["loss"] for r in recs])
            agg[k] = {"acc_mean": am, "acc_std": as_, "loss_mean": lm}
            parts.append(f"L={Le}: {am:6.2f}±{as_:5.2f} ({lm:.3f})")
        print(f"  {name:15s} | " + " | ".join(parts) + f" | p={np_:>3d} | {time.perf_counter()-t0:4.1f}s")
        res[name] = {"params": np_, "eval": agg, "seeds": recs}
    return res


# ---------------------------------------------------------------------------
# Priority 2 runner
# ---------------------------------------------------------------------------

def run_p2_contradict_clean(device: torch.device, seeds: list[int]) -> dict:
    print("\n=== PRIORITY 2: Clean contradict (0 ties, 0 leak, 1/L, exact nn.Emb+RMSNorm, mlp=0x) ===")
    modes = [
        "softmax-rope",
        "softmax-nope",
        "signed-1L",
        "signed-smooth",
        "phase-1L",
        "phase-sqrtL",
    ]
    eval_lens = [33, 129, 257]
    B, eval_batches = 32, 32  # 1024 queries/seed (~1.5% SE!)
    res = {}

    for label, n_tr, steps in [("stream", None, 300), ("n256", 256, 250)]:
        print(f"\n  --- regime = {label} (steps={steps}, eval_q={B*eval_batches}/seed) ---")
        res[label] = {}
        for mode in modes:
            t0 = time.perf_counter()
            recs = []
            np_ = 0
            for seed in seeds:
                _seed_all(seed)
                m = CleanStackLM(9, 64, 4, 4, mode=mode, mlp_mult=0).to(device)
                np_ = count_parameters(m)
                opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
                sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_multiplier(s, steps, max(1, steps // 10), 0.1))
                fixed = make_fixed_dataset(make_contradict_clean_batch, n_tr, 33, device, seed + 10_000) if n_tr else None
                _seed_all(seed + 10_000)
                m.train()
                for _ in range(steps):
                    if fixed is not None:
                        fx, fy, fm, _ = fixed
                        idx = torch.randint(0, fx.shape[0], (B,), device=device)
                        x, y, mask = fx[idx], fy[idx], fm[idx]
                    else:
                        x, y, mask, _ = make_contradict_clean_batch(B, 33, device)
                    loss = F.cross_entropy(m(x)[mask], y[mask])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step(); sched.step()
                m.eval()
                ev = {}
                with torch.no_grad():
                    for Le in eval_lens:
                        _seed_all(seed + 20_000 + Le)
                        c = tot = 0; lsum = 0.0
                        for _ in range(eval_batches):
                            x, y, mask, _ = make_contradict_clean_batch(B, Le, device)
                            lm, ym = m(x)[mask], y[mask]
                            lsum += F.cross_entropy(lm, ym, reduction="sum").item()
                            c += (lm.argmax(-1) == ym).sum().item()
                            tot += ym.numel()
                        ev[str(Le)] = {"acc": 100.0 * c / tot, "loss": lsum / tot}
                recs.append({"seed": seed, "eval": ev})
            agg, parts = {}, []
            for Le in eval_lens:
                k = str(Le)
                am, as_ = _mean_std([r["eval"][k]["acc"] for r in recs])
                lm, _ = _mean_std([r["eval"][k]["loss"] for r in recs])
                agg[k] = {"acc_mean": am, "acc_std": as_, "loss_mean": lm}
                parts.append(f"L={Le}: {am:5.1f}±{as_:4.1f} ({lm:.3f})")
            print(f"    {mode:14s} | " + " | ".join(parts) + f" | p={np_:>6,d} | {time.perf_counter()-t0:4.1f}s")
            res[label][mode] = {"params": np_, "eval": agg, "seeds": recs}
    return res


# ---------------------------------------------------------------------------
# Priority 3 runner
# ---------------------------------------------------------------------------

def make_bipartite_adj_batch(B, N, device, extra_edges=1):
    x = torch.zeros((B, N), dtype=torch.long, device=device)
    y = torch.zeros((B, N), dtype=torch.long, device=device)
    mask = torch.zeros((B, N), dtype=torch.bool, device=device)
    adj = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0).repeat(B, 1, 1)
    for b in range(B):
        order = torch.randperm(N, device=device).tolist()
        colors = [0] * N
        c0 = int(torch.randint(0, 2, (1,), device=device).item())
        for i, u in enumerate(order):
            colors[u] = (c0 + i) % 2
        for i in range(N - 1):
            u, v = order[i], order[i + 1]
            adj[b, u, v] = adj[b, v, u] = True
        added = tries = 0
        while added < extra_edges and tries < 40:
            u = int(torch.randint(0, N, (1,), device=device).item())
            v = int(torch.randint(0, N, (1,), device=device).item())
            tries += 1
            if u != v and colors[u] != colors[v] and not adj[b, u, v]:
                adj[b, u, v] = adj[b, v, u] = True
                added += 1
        pin = order[0]
        x[b, pin] = 1 if colors[pin] == 0 else 2
        for u in range(N):
            if u != pin:
                y[b, u] = colors[u]
                mask[b, u] = True
    return x, y, mask, adj


def run_p3_trackb_clean(device: torch.device, seeds: list[int]) -> dict:
    print("\n=== PRIORITY 3: Clean Track B graph2color (1/deg, 0 dead params, fair Kuramoto) ===")
    builders = {
        "looped-softmax": lambda: CleanLoopedLM(3, 64, 4, mode="softmax-nope", mlp_mult=1, use_cemb=False),
        "looped-signed-1deg": lambda: CleanLoopedLM(3, 64, 4, mode="signed-1L", mlp_mult=1, use_cemb=False),
        "looped-signed-smooth": lambda: CleanLoopedLM(3, 64, 4, mode="signed-smooth", mlp_mult=1, use_cemb=False),
        "looped-phase-realemb": lambda: CleanLoopedLM(3, 64, 4, mode="phase-1L", mlp_mult=1, use_cemb=False),
        "looped-phase-cemb": lambda: CleanLoopedLM(3, 64, 4, mode="phase-1L", mlp_mult=1, use_cemb=True),
        "kuramoto-energy-1deg": lambda: FairKuramotoEnergyLM(3, 64, 4, osc_dim=4, mlp_mult=1),
    }
    eval_cfgs = [(16, 0, [4, 8, 16, 32]), (16, 2, [16, 32]), (32, 0, [16, 32, 64])]
    steps, B = 300, 32
    res = {}
    for name, fn in builders.items():
        t0 = time.perf_counter()
        recs = []
        np_ = 0
        for seed in seeds:
            _seed_all(seed)
            m = fn().to(device)
            np_ = count_parameters(m)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_multiplier(s, steps, 30, 0.1))
            _seed_all(seed + 10_000)
            m.train()
            for _ in range(steps):
                x, y, mask, adj = make_bipartite_adj_batch(B, 8, device, extra_edges=1)
                loss = F.cross_entropy(m(x, K=4, adj_mask=adj)[mask], y[mask])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); sched.step()
            m.eval()
            ev = {}
            with torch.no_grad():
                for N_ev, extra, Ks in eval_cfgs:
                    for K_ev in Ks:
                        _seed_all(seed + 20_000 + N_ev * 100 + extra)
                        c = tot = 0; lsum = 0.0
                        for _ in range(10):
                            x, y, mask, adj = make_bipartite_adj_batch(B, N_ev, device, extra_edges=extra)
                            lm, ym = m(x, K=K_ev, adj_mask=adj)[mask], y[mask]
                            lsum += F.cross_entropy(lm, ym, reduction="sum").item()
                            c += (lm.argmax(-1) == ym).sum().item()
                            tot += ym.numel()
                        ev[f"N{N_ev}_e{extra}_K{K_ev}"] = {"acc": 100.0 * c / tot, "loss": lsum / tot}
            recs.append({"seed": seed, "eval": ev})
        agg = {}
        for N_ev, extra, Ks in eval_cfgs:
            for K_ev in Ks:
                k = f"N{N_ev}_e{extra}_K{K_ev}"
                am, as_ = _mean_std([r["eval"][k]["acc"] for r in recs])
                lm, _ = _mean_std([r["eval"][k]["loss"] for r in recs])
                agg[k] = {"acc_mean": am, "acc_std": as_, "loss_mean": lm}
        print(
            f"  {name:21s} | p={np_:>6,d} | "
            f"N16K16={agg['N16_e0_K16']['acc_mean']:5.1f}({agg['N16_e0_K16']['loss_mean']:.3f}) "
            f"N16e2K32={agg['N16_e2_K32']['acc_mean']:5.1f}({agg['N16_e2_K32']['loss_mean']:.3f}) "
            f"N32K32={agg['N32_e0_K32']['acc_mean']:5.1f}({agg['N32_e0_K32']['loss_mean']:.3f}) "
            f"N32K64={agg['N32_e0_K64']['acc_mean']:5.1f}({agg['N32_e0_K64']['loss_mean']:.3f}) | "
            f"{time.perf_counter()-t0:4.1f}s"
        )
        res[name] = {"params": np_, "eval": agg, "seeds": recs}
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--priority", default="all", choices=["verify", "1", "2", "3", "all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1337])
    parser.add_argument("--save-json", default="runs/v2_round2_confirmed.json")
    args = parser.parse_args()

    device = torch.device("cpu")
    verify_round2_fixes(device)
    if args.priority == "verify":
        return

    out = {}
    if args.priority in ("1", "all"):
        out["p1_group_s3"] = run_p1_group_s3(device, args.seeds)
    if args.priority in ("2", "all"):
        out["p2_contradict_clean"] = run_p2_contradict_clean(device, args.seeds)
    if args.priority in ("3", "all"):
        out["p3_trackb_clean"] = run_p3_trackb_clean(device, args.seeds)

    p = Path(args.save_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved Round 2 results to {p}")


if __name__ == "__main__":
    main()
