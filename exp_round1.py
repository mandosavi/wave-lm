"""
Round 1 deep-probe experiments isolating every confound found after Stage 1:
  1. contradict (2x2 factorial + NoPE control + sample efficiency N + L_eval=129,257):
       - transformer (RoPE softmax, nn.Embedding + RMSNorm)
       - transformer-nope (NoPE softmax, exact same pos-free footing as Phase/Signed!)
       - real-signed-cos (nn.Embedding + RMSNorm)
       - real-signed-cos-cemb (ComplexEmbedding + ComplexRMSNorm)
       - phase-realemb (nn.Embedding + RMSNorm, PhaseTransportAttention)
       - track-a-phase (ComplexEmbedding + ComplexRMSNorm, PhaseTransportAttention)
     Isolates: (a) RoPE drift vs softmax, (b) ComplexEmbedding/Norm vs attention kernel,
               (c) real signed [-1, +1] vs 2D complex phase transport e^{i delta_phi}.
  2. group_s3 (pure multiplicative U(1) vs U(2) non-commutative GHRR, L_tr=16 -> L_ev=64,256):
       - pure-u1 (commutative M_t = e^{i theta_t} M_{t-1})
       - pure-u2-ghrr (non-commutative M_t = U_t @ M_{t-1}, Cayley U(2))
       - real-rot-group (2x2 real SO(2) commutative control)
     Tests exact non-abelian group composition and 16x extrapolation!
  3. role_bind (multi-hop directed transfer, causal, L_tr=36 -> L_ev=36, 72):
       - transformer-nope, real-mix+softmax, real-signed-cos, track-a-phase, track-a-ghrr
  4. graph2color_adj (Track B synthesis, N_tr=8, K_tr=4 -> N_ev=16, K_ev=4,8,16,32):
       - looped-transformer (baseline, 100% in Stage 1)
       - looped-signed (real signed cosine attention looped)
       - looped-phase (PhaseTransportAttention looped — synthesis!)
       - kuramoto-no-omega (AKOrN without perpetual natural-freq spin)
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks import _lr_multiplier, _mean_std, _seed_all
from tasks_v2 import make_contradict_batch, make_fixed_dataset, make_group_s3_batch, make_role_bind_batch
from wave_lm import ComplexEmbedding, ComplexRMSNorm, RMSNorm, cmul, count_parameters
from wave_v2 import (
    KuramotoWaveBlock,
    PhaseTransportAttention,
    RealSignedCosineAttention,
    RealV2Block,
    cayley_u2,
    mat2_mul,
)


# ---------------------------------------------------------------------------
# 1. Clean 2x2 factorial + NoPE models for contradict & role_bind
# ---------------------------------------------------------------------------

class NoPEAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, causal: bool = True, mlp_mult: int = 0):
        super().__init__()
        self.causal = causal
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.mlp = (
            nn.Sequential(nn.Linear(d_model, d_model * mlp_mult), nn.GELU(), nn.Linear(d_model * mlp_mult, d_model))
            if mlp_mult > 0
            else None
        )
        self.norm2 = RMSNorm(d_model) if self.mlp is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.out_proj(y.transpose(1, 2).contiguous().view(B, L, D))
        if self.mlp is not None and self.norm2 is not None:
            x = x + self.mlp(self.norm2(x))
        return x


class RealNoPELM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, n_layers: int = 4, n_heads: int = 4, mlp_mult: int = 0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([NoPEAttnBlock(d_model, n_heads, True, mlp_mult) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


class PhaseRealEmbLM(nn.Module):
    """Exact same nn.Embedding + RMSNorm as real-signed-cos, ONLY kernel is PhaseTransportAttention."""

    def __init__(self, vocab_size: int, d_model: int = 64, n_layers: int = 4, n_heads: int = 4, mlp_mult: int = 0):
        super().__init__()
        self.c_dim = d_model // 2
        self.emb = nn.Embedding(vocab_size, d_model)
        self.norms1 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.mixers = nn.ModuleList([PhaseTransportAttention(self.c_dim, n_heads, causal=True) for _ in range(n_layers)])
        self.mlp_mult = mlp_mult
        if mlp_mult > 0:
            self.norms2 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
            self.mlps = nn.ModuleList(
                [nn.Sequential(nn.Linear(d_model, d_model * mlp_mult), nn.GELU(), nn.Linear(d_model * mlp_mult, d_model)) for _ in range(n_layers)]
            )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for i, (n1, mx) in enumerate(zip(self.norms1, self.mixers)):
            h = n1(x)
            hr, hi = h.chunk(2, dim=-1)
            dr, di = mx(hr, hi)
            x = x + torch.cat([dr, di], dim=-1)
            if self.mlp_mult > 0:
                x = x + self.mlps[i](self.norms2[i](x))
        return self.head(self.norm(x))


class SignedCosComplexEmbLM(nn.Module):
    """Exact same ComplexEmbedding + ComplexRMSNorm as track-a-phase, ONLY kernel is RealSignedCosineAttention."""

    def __init__(self, vocab_size: int, d_model: int = 64, n_layers: int = 4, n_heads: int = 4, mlp_mult: int = 0):
        super().__init__()
        c_dim = d_model // 2
        self.emb = ComplexEmbedding(vocab_size, c_dim)
        self.norms1 = nn.ModuleList([ComplexRMSNorm(c_dim) for _ in range(n_layers)])
        self.mixers = nn.ModuleList([RealSignedCosineAttention(d_model, n_heads, causal=True) for _ in range(n_layers)])
        self.mlp_mult = mlp_mult
        if mlp_mult > 0:
            self.norms2 = nn.ModuleList([ComplexRMSNorm(c_dim) for _ in range(n_layers)])
            self.mlps = nn.ModuleList(
                [nn.Sequential(nn.Linear(d_model, d_model * mlp_mult), nn.GELU(), nn.Linear(d_model * mlp_mult, d_model)) for _ in range(n_layers)]
            )
        self.norm = ComplexRMSNorm(c_dim)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        re, im = self.emb(idx)
        for i, (n1, mx) in enumerate(zip(self.norms1, self.mixers)):
            nr, ni = n1(re, im)
            dr, di = mx(torch.cat([nr, ni], dim=-1)).chunk(2, dim=-1)
            re, im = re + dr, im + di
            if self.mlp_mult > 0:
                nr2, ni2 = self.norms2[i](re, im)
                fr, fi = self.mlps[i](torch.cat([nr2, ni2], dim=-1)).chunk(2, dim=-1)
                re, im = re + fr, im + fi
        re, im = self.norm(re, im)
        return self.head(torch.cat([re, im], dim=-1))


# ---------------------------------------------------------------------------
# 2. Pure multiplicative group-action models: U(1) vs U(2) GHRR
# ---------------------------------------------------------------------------

def mat2_prefix_prod(ar: torch.Tensor, ai: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inclusive left-prefix matrix product M_t = A_t @ M_{t-1} in O(log L) parallel depth."""
    L = ar.shape[1]
    pr, pi = ar, ai
    step = 1
    while step < L:
        npr, npi = mat2_mul(pr[:, step:], pi[:, step:], pr[:, :-step], pi[:, :-step])
        pr = torch.cat([pr[:, :step], npr], dim=1)
        pi = torch.cat([pi[:, :step], npi], dim=1)
        step <<= 1
    return pr, pi


def u1_prefix_prod(ar: torch.Tensor, ai: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inclusive commutative complex prefix product m_t = a_t * m_{t-1} in O(log L)."""
    L = ar.shape[1]
    pr, pi = ar, ai
    step = 1
    while step < L:
        npr, npi = cmul(pr[:, step:], pi[:, step:], pr[:, :-step], pi[:, :-step])
        pr = torch.cat([pr[:, :step], npr], dim=1)
        pi = torch.cat([pi[:, :step], npi], dim=1)
        step <<= 1
    return pr, pi


class PureU1GroupLM(nn.Module):
    """Pure commutative U(1) product model: m_t = e^{i theta(x_t)} * m_{t-1}."""

    def __init__(self, vocab_size: int, groups: int = 8):
        super().__init__()
        self.groups = groups
        self.theta = nn.Embedding(vocab_size, groups * 2)  # matches param budget close to U(2)
        nn.init.uniform_(self.theta.weight, -math.pi, math.pi)
        self.head = nn.Linear(groups * 4, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        th = self.theta(idx).float()
        ar, ai = torch.cos(th), torch.sin(th)
        pr, pi = u1_prefix_prod(ar, ai)
        return self.head(torch.cat([pr, pi], dim=-1))


class PureU2GHRRGroupLM(nn.Module):
    """Pure non-commutative U(2) GHRR product model: M_t = U(x_t) @ M_{t-1}."""

    def __init__(self, vocab_size: int, groups: int = 4):
        super().__init__()
        self.groups = groups
        self.u_params = nn.Embedding(vocab_size, groups * 4)
        nn.init.normal_(self.u_params.weight, 0.0, 0.5)
        # 4 complex entries per 2x2 matrix -> 8 real features per group
        self.head = nn.Linear(groups * 8, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, L = idx.shape
        up = self.u_params(idx).view(B, L, self.groups, 4).float()
        ur, ui = cayley_u2(up)
        pr, pi = mat2_prefix_prod(ur, ui)
        feat = torch.cat([pr.reshape(B, L, -1), pi.reshape(B, L, -1)], dim=-1)
        return self.head(feat)


# ---------------------------------------------------------------------------
# 3. Track B Synthesis: Looped Phase / Signed / Fixed Kuramoto (adj-masked)
# ---------------------------------------------------------------------------

def _phase_attn_adj(mixer: PhaseTransportAttention, re: torch.Tensor, im: torch.Tensor, adj: torch.Tensor):
    B, L, D = re.shape
    q, k, v = mixer.qkv(torch.cat([re, im], dim=-1)).chunk(3, dim=-1)

    def sh(t):
        r, i = t.chunk(2, dim=-1)
        return r.view(B, L, mixer.n_heads, mixer.hd).transpose(1, 2), i.view(B, L, mixer.n_heads, mixer.hd).transpose(1, 2)

    qr, qi = sh(q); kr, ki = sh(k); vr, vi = sh(v)
    qr, qi = qr * torch.rsqrt((qr * qr + qi * qi).sum(-1, keepdim=True) + mixer.eps), qi * torch.rsqrt((qr * qr + qi * qi).sum(-1, keepdim=True) + mixer.eps)
    kr, ki = kr * torch.rsqrt((kr * kr + ki * ki).sum(-1, keepdim=True) + mixer.eps), ki * torch.rsqrt((kr * kr + ki * ki).sum(-1, keepdim=True) + mixer.eps)
    cr = torch.matmul(qr, kr.transpose(-1, -2)) + torch.matmul(qi, ki.transpose(-1, -2))
    ci = torch.matmul(qi, kr.transpose(-1, -2)) - torch.matmul(qr, ki.transpose(-1, -2))
    mag2 = cr * cr + ci * ci
    mag = torch.sqrt(mag2 + mixer.eps)
    inv_m = torch.rsqrt(mag2 + mixer.eps)
    pr, pi = cr * inv_m, ci * inv_m
    m = adj.unsqueeze(1)
    deg = m.sum(-1, keepdim=True).clamp(min=1).to(mag.dtype)
    gate = torch.sigmoid(mixer.gate_scale * mag + mixer.gate_bias).masked_fill(~m, 0.0) / deg.sqrt()
    wr, wi = gate * pr, gate * pi
    yr = (torch.matmul(wr, vr) - torch.matmul(wi, vi)).transpose(1, 2).contiguous().view(B, L, D)
    yi = (torch.matmul(wr, vi) + torch.matmul(wi, vr)).transpose(1, 2).contiguous().view(B, L, D)
    return mixer.out_proj(torch.cat([yr, yi], dim=-1)).chunk(2, dim=-1)


def _signed_attn_adj(mixer: RealSignedCosineAttention, x: torch.Tensor, adj: torch.Tensor):
    B, L, D = x.shape
    q, k, v = mixer.qkv(x).chunk(3, dim=-1)
    q = q.view(B, L, mixer.n_heads, mixer.hd).transpose(1, 2)
    k = k.view(B, L, mixer.n_heads, mixer.hd).transpose(1, 2)
    v = v.view(B, L, mixer.n_heads, mixer.hd).transpose(1, 2)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + mixer.eps)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + mixer.eps)
    c = torch.matmul(q, k.transpose(-1, -2))
    mag = torch.sqrt(c * c + mixer.eps)
    sign_c = c * torch.rsqrt(c * c + mixer.eps)
    m = adj.unsqueeze(1)
    deg = m.sum(-1, keepdim=True).clamp(min=1).to(c.dtype)
    gate = torch.sigmoid(mixer.gate_scale * mag + mixer.gate_bias).masked_fill(~m, 0.0) / deg.sqrt()
    w = gate * sign_c
    return mixer.out_proj(torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, D))


class LoopedPhaseAdjLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, mlp_mult: int = 1):
        super().__init__()
        c_dim = d_model // 2
        self.emb = ComplexEmbedding(vocab_size, c_dim)
        self.inj = nn.Linear(d_model * 2, d_model, bias=False)
        self.n1 = ComplexRMSNorm(c_dim)
        self.attn = PhaseTransportAttention(c_dim, n_heads, causal=False)
        self.n2 = ComplexRMSNorm(c_dim)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * mlp_mult), nn.GELU(), nn.Linear(d_model * mlp_mult, d_model)) if mlp_mult > 0 else None
        self.norm = ComplexRMSNorm(c_dim)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, K: int = 4, adj_mask: torch.Tensor | None = None) -> torch.Tensor:
        r0, i0 = self.emb(idx)
        x0 = torch.cat([r0, i0], dim=-1)
        re, im = r0, i0
        for _ in range(K):
            hr, hi = self.inj(torch.cat([re, im, x0], dim=-1)).chunk(2, dim=-1)
            nr, ni = self.n1(hr, hi)
            dr, di = _phase_attn_adj(self.attn, nr, ni, adj_mask)
            re, im = hr + dr, hi + di
            if self.mlp is not None:
                nr2, ni2 = self.n2(re, im)
                fr, fi = self.mlp(torch.cat([nr2, ni2], dim=-1)).chunk(2, dim=-1)
                re, im = re + fr, im + fi
        re, im = self.norm(re, im)
        return self.head(torch.cat([re, im], dim=-1))


class LoopedSignedAdjLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, mlp_mult: int = 1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.inj = nn.Linear(d_model * 2, d_model, bias=False)
        self.n1 = RMSNorm(d_model)
        self.attn = RealSignedCosineAttention(d_model, n_heads, causal=False)
        self.n2 = RMSNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * mlp_mult), nn.GELU(), nn.Linear(d_model * mlp_mult, d_model)) if mlp_mult > 0 else None
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, K: int = 4, adj_mask: torch.Tensor | None = None) -> torch.Tensor:
        x0 = self.emb(idx)
        x = x0
        for _ in range(K):
            h = self.inj(torch.cat([x, x0], dim=-1))
            h = h + _signed_attn_adj(self.attn, self.n1(h), adj_mask)
            if self.mlp is not None:
                h = h + self.mlp(self.n2(h))
            x = h
        return self.head(self.norm(x))


class KuramotoNoOmegaLM(nn.Module):
    """AKOrN ablation with omega=0 (removes perpetual spin on solved nodes!)."""

    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, mlp_mult: int = 1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.kuramoto = KuramotoWaveBlock(d_model, osc_dim=4, n_heads=n_heads, causal=False)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * mlp_mult), nn.GELU(), nn.Linear(d_model * mlp_mult, d_model)) if mlp_mult > 0 else None
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, K: int = 4, adj_mask: torch.Tensor | None = None) -> torch.Tensor:
        x0 = self.emb(idx)
        B, L, D = x0.shape
        c = self.kuramoto.stim_proj(x0).view(B, L, self.kuramoto.n_osc, self.kuramoto.osc_dim)
        z = x0.view(B, L, self.kuramoto.n_osc, self.kuramoto.osc_dim)
        z = z * torch.rsqrt((z * z).sum(-1, keepdim=True) + 1e-6)
        eta = F.softplus(self.kuramoto.log_step)
        for _ in range(K):
            f = self.kuramoto._coupling(z.view(B, L, D), adj_mask=adj_mask).view(B, L, self.kuramoto.n_osc, self.kuramoto.osc_dim)
            v = c + f
            tang = v - (v * z).sum(-1, keepdim=True) * z
            z = z + eta * tang
            z = z * torch.rsqrt((z * z).sum(-1, keepdim=True) + 1e-6)
        zf = z.view(B, L, D)
        if self.mlp is not None:
            zf = zf + self.mlp(self.norm(zf))
        return self.head(self.norm(zf))


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------

def run_contradict_2x2(device: torch.device, seeds: list[int]) -> dict:
    from wave_v2 import build_v2_model

    print("\n=== EXP A: contradict 2x2 Factorial + NoPE Control + Multi-Length Extrap (mlp=0x) ===")
    vocab = 9
    builders = {
        "transformer-rope": lambda: build_v2_model("transformer", vocab, 64, 4, causal=True, mlp_mult=0),
        "transformer-nope": lambda: RealNoPELM(vocab, 64, 4, 4, mlp_mult=0),
        "signed-realemb": lambda: build_v2_model("real-signed-cos", vocab, 64, 4, causal=True, mlp_mult=0),
        "signed-cemb": lambda: SignedCosComplexEmbLM(vocab, 64, 4, 4, mlp_mult=0),
        "phase-realemb": lambda: PhaseRealEmbLM(vocab, 64, 4, 4, mlp_mult=0),
        "phase-cemb": lambda: build_v2_model("track-a-phase", vocab, 64, 4, causal=True, mlp_mult=0),
    }
    n_trains = [128, 256, 512]
    eval_lens = [33, 129, 257]
    steps = 250
    B = 32
    results = {}

    for n_tr in n_trains:
        print(f"\n  --- n_train = {n_tr} ---")
        results[str(n_tr)] = {}
        for name, fn in builders.items():
            t0 = time.perf_counter()
            recs = []
            np_ = 0
            for seed in seeds:
                _seed_all(seed)
                m = fn().to(device)
                np_ = count_parameters(m)
                opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
                sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_multiplier(s, steps, 25, 0.1))
                fx, fy, fm, _ = make_fixed_dataset(make_contradict_batch, n_tr, 33, device, seed + 10_000)
                _seed_all(seed + 10_000)
                m.train()
                for _ in range(steps):
                    idx = torch.randint(0, fx.shape[0], (B,), device=device)
                    logits = m(fx[idx])
                    loss = F.cross_entropy(logits[fm[idx]], fy[idx][fm[idx]])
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
                        for _ in range(16):
                            x, y, mask, _ = make_contradict_batch(B, Le, device)
                            lm, ym = m(x)[mask], y[mask]
                            lsum += F.cross_entropy(lm, ym, reduction="sum").item()
                            c += (lm.argmax(-1) == ym).sum().item()
                            tot += ym.numel()
                        ev[str(Le)] = {"acc": 100.0 * c / tot, "loss": lsum / tot}
                recs.append({"seed": seed, "eval": ev})
            agg = {}
            parts = []
            for Le in eval_lens:
                k = str(Le)
                am, as_ = _mean_std([r["eval"][k]["acc"] for r in recs])
                lm, _ = _mean_std([r["eval"][k]["loss"] for r in recs])
                agg[k] = {"acc_mean": am, "acc_std": as_, "loss_mean": lm}
                parts.append(f"L={Le}: {am:5.1f}±{as_:4.1f} ({lm:.2f})")
            print(f"    {name:18s} | " + " | ".join(parts) + f" | p={np_:>6,d} | {time.perf_counter()-t0:4.1f}s")
            results[str(n_tr)][name] = {"params": np_, "eval": agg, "seeds": recs}
    return results


def run_pure_group_s3(device: torch.device, seeds: list[int]) -> dict:
    print("\n=== EXP B: Pure Multiplicative U(1) vs U(2) GHRR on S_3 (L_tr=16 -> L_ev=16,64,256) ===")
    builders = {
        "pure-u1-comm": lambda: PureU1GroupLM(6, groups=8),
        "pure-u2-ghrr": lambda: PureU2GHRRGroupLM(6, groups=4),
    }
    eval_lens = [16, 64, 256]
    steps = 400
    B = 32
    results = {}
    for name, fn in builders.items():
        t0 = time.perf_counter()
        recs = []
        np_ = 0
        for seed in seeds:
            _seed_all(seed)
            m = fn().to(device)
            np_ = count_parameters(m)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_multiplier(s, steps, 40, 0.1))
            _seed_all(seed + 10_000)
            m.train()
            for _ in range(steps):
                x, y, mask, _ = make_group_s3_batch(B, 16, device)
                logits = m(x)
                loss = F.cross_entropy(logits[mask], y[mask])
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
        agg = {}
        parts = []
        for Le in eval_lens:
            k = str(Le)
            am, as_ = _mean_std([r["eval"][k]["acc"] for r in recs])
            lm, _ = _mean_std([r["eval"][k]["loss"] for r in recs])
            agg[k] = {"acc_mean": am, "acc_std": as_, "loss_mean": lm}
            parts.append(f"L={Le}: {am:6.2f}±{as_:4.2f} ({lm:.3f})")
        print(f"  {name:16s} | " + " | ".join(parts) + f" | p={np_:>4,d} | {time.perf_counter()-t0:4.1f}s")
        results[name] = {"params": np_, "eval": agg, "seeds": recs}
    return results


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
        while added < extra_edges and tries < 30:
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


def run_trackb_synthesis(device: torch.device, seeds: list[int]) -> dict:
    from wave_v2 import build_v2_model

    print("\n=== EXP C: Track B Synthesis (N_tr=8, K_tr=4 -> N_ev=16, K_ev=4,8,16,32) ===")
    builders = {
        "looped-softmax": lambda: build_v2_model("looped-transformer", 3, 64, causal=False, mlp_mult=1, default_K=4),
        "looped-signed": lambda: LoopedSignedAdjLM(3, 64, 4, mlp_mult=1),
        "looped-phase": lambda: LoopedPhaseAdjLM(3, 64, 4, mlp_mult=1),
        "kuramoto-no-omega": lambda: KuramotoNoOmegaLM(3, 64, 4, mlp_mult=1),
    }
    K_evs = [4, 8, 16, 32]
    steps = 300
    B = 32
    results = {}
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
                for K_ev in K_evs:
                    _seed_all(seed + 20_000)
                    c = tot = 0; lsum = 0.0
                    for _ in range(12):
                        x, y, mask, adj = make_bipartite_adj_batch(B, 16, device, extra_edges=0)
                        lm, ym = m(x, K=K_ev, adj_mask=adj)[mask], y[mask]
                        lsum += F.cross_entropy(lm, ym, reduction="sum").item()
                        c += (lm.argmax(-1) == ym).sum().item()
                        tot += ym.numel()
                    ev[str(K_ev)] = {"acc": 100.0 * c / tot, "loss": lsum / tot}
            recs.append({"seed": seed, "eval_by_k": ev})
        agg = {}
        parts = []
        for K_ev in K_evs:
            k = str(K_ev)
            am, as_ = _mean_std([r["eval_by_k"][k]["acc"] for r in recs])
            lm, _ = _mean_std([r["eval_by_k"][k]["loss"] for r in recs])
            agg[k] = {"acc_mean": am, "acc_std": as_, "loss_mean": lm}
            parts.append(f"K={K_ev}: {am:6.2f}±{as_:4.2f} ({lm:.3f})")
        print(f"  {name:18s} | " + " | ".join(parts) + f" | p={np_:>6,d} | {time.perf_counter()-t0:4.1f}s")
        results[name] = {"params": np_, "eval_by_k": agg, "seeds": recs}
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="all", choices=["a", "b", "c", "all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1337])
    parser.add_argument("--save-json", default="runs/v2_round1_deep.json")
    args = parser.parse_args()

    device = torch.device("cpu")
    out = {}
    if args.exp in ("a", "all"):
        out["contradict_2x2"] = run_contradict_2x2(device, args.seeds)
    if args.exp in ("b", "all"):
        out["pure_group_s3"] = run_pure_group_s3(device, args.seeds)
    if args.exp in ("c", "all"):
        out["trackb_synthesis"] = run_trackb_synthesis(device, args.seeds[:3])

    p = Path(args.save_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved Round 1 results to {p}")


if __name__ == "__main__":
    main()
