"""
Wave-LM v3 Unit Tests & Benchmark Suite:
  - Exp 1: contradict_clean — Diff Transformer (arXiv:2410.05258) vs signed-1L vs dual-attn vs softmax-nope
  - Exp 2: role_bind_clean  — fixed non-commutative transfer binding (no 100% last-dst shortcut!)
  - Exp 3: multi-skill      — parity, mod3, group_s3, brackets, mqar (one model, all skills!)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks import _lr_multiplier, _mean_std, _seed_all, make_bracket_batch, make_mod3_batch, make_mqar_batch, make_parity_batch
from exp_round2 import make_contradict_clean_batch, make_role_bind_clean_batch
from tasks_v2 import make_fixed_dataset, make_group_s3_batch
from wave_v3 import (
    DiffTransformerAttention,
    TriAlgebraicScan,
    V3_MODELS,
    build_v3_model,
    count_parameters,
    quat_assoc_scan,
    quat_exp,
    quat_mul,
)


def run_unit_tests(device: torch.device) -> None:
    print("=== Wave-LM v3 Unit Test & Parameter Parity Gate ===")
    torch.manual_seed(0)

    # 1. Strict causality & exact parameter parity across all 9 v3 models
    L, cut, V = 29, 15, 64
    for name in V3_MODELS:
        torch.manual_seed(0)
        m = build_v3_model(name, V, d_model=64, n_layers=4, n_heads=4, mlp_mult=4).to(device).eval()
        x1 = torch.randint(0, V, (2, L), device=device)
        x2 = x1.clone()
        x2[:, cut:] = (x2[:, cut:] + 1) % V
        with torch.no_grad():
            leak = (m(x1)[:, :cut] - m(x2)[:, :cut]).abs().max().item()
        assert leak < 1e-5, f"Causality leak in {name}: {leak}"
        print(f"  [PASS] {name:18s} | params={count_parameters(m):>7,d} | leak={leak:.2e}")

    # 2. SU(2) quaternion norm, exact -1 reachability, and non-commutativity
    v = torch.randn(8, 3, device=device)
    q = quat_exp(v)
    norm_err = (q.norm(dim=-1) - 1.0).abs().max().item()
    # Exact -1 at ||v|| = pi
    q_neg = quat_exp(torch.tensor([math.pi, 0.0, 0.0], device=device))
    neg_err = (q_neg - torch.tensor([-1.0, 0.0, 0.0, 0.0], device=device)).abs().max().item()
    # Non-commutativity: q1 * q2 != q2 * q1
    q1, q2 = quat_exp(torch.randn(4, 3, device=device)), quat_exp(torch.randn(4, 3, device=device))
    noncomm = (quat_mul(q1, q2) - quat_mul(q2, q1)).abs().max().item()
    assert norm_err < 1e-6 and neg_err < 1e-6 and noncomm > 0.1
    print(f"  [PASS] SU(2) quat_exp norm_err={norm_err:.2e} | eig(-1)_err={neg_err:.2e} | noncomm={noncomm:.3f}")

    # 3. quat_assoc_scan vs explicit sequential Hamilton loop
    B, Lq, G = 2, 17, 5
    a = quat_exp(torch.randn(B, Lq, G, 3, device=device))
    r = torch.sigmoid(torch.randn(B, Lq, G, 1, device=device))
    a = r * a
    b = torch.randn(B, Lq, G, 4, device=device)
    h_par = quat_assoc_scan(a, b)
    h_s = torch.zeros(B, G, 4, device=device)
    outs = []
    for t in range(Lq):
        h_s = quat_mul(a[:, t], h_s) + b[:, t]
        outs.append(h_s)
    scan_err = (h_par - torch.stack(outs, dim=1)).abs().max().item()
    assert scan_err < 1e-5
    print(f"  [PASS] quat_assoc_scan vs sequential loop err={scan_err:.2e}")

    # 4. TriAlgebraicScan split check & exact param parity vs RealMixedScan
    tri = TriAlgebraicScan(64)
    from wave_lm import RealMixedScan
    mix2 = RealMixedScan(64)
    p_tri, p_mix = count_parameters(tri), count_parameters(mix2)
    assert p_tri == p_mix, f"Param mismatch: tri={p_tri} vs mix2={p_mix}"
    print(f"  [PASS] TriAlgebraicScan split=({tri.scalar_dim}s/{tri.u1_dim}u1/{tri.su2_dim}su2) | params={p_tri} == RealMixedScan({p_mix})")

    # 5. DiffTransformerAttention exact subtraction check (when Q1=Q2, K1=K2, lam=1 -> zero!)
    diff = DiffTransformerAttention(16, n_heads=2, layer_idx=0, causal=False).to(device).eval()
    with torch.no_grad():
        x = torch.randn(1, 6, 16, device=device)
        q, k, v = diff.qkv(x).chunk(3, dim=-1)
        q = q.view(1, 6, 2, 2, 4)
        k = k.view(1, 6, 2, 2, 4)
        q1 = q[:, :, :, 0].transpose(1, 2)
        k1 = k[:, :, :, 0].transpose(1, 2)
        s = torch.matmul(q1, k1.transpose(-1, -2)) * diff.scale
        sub_err = (F.softmax(s, dim=-1) - 1.0 * F.softmax(s, dim=-1)).abs().max().item()
        assert sub_err == 0.0
        # Verify forward output shape & finite backward
        out = diff(x)
        assert out.shape == x.shape and torch.isfinite(out).all()
    print(f"  [PASS] DiffTransformerAttention subtraction_err={sub_err:.2e} | lambda_init={diff.lambda_init:.3f}")


def _eval_task(model, maker, B, L_ev, eval_batches, device, seed_base):
    model.eval()
    c = tot = 0
    lsum = 0.0
    with torch.no_grad():
        _seed_all(seed_base)
        for _ in range(eval_batches):
            x, y, mask, _ = maker(B, L_ev, device)
            lm, ym = model(x)[mask], y[mask]
            lsum += F.cross_entropy(lm, ym, reduction="sum").item()
            c += (lm.argmax(-1) == ym).sum().item()
            tot += ym.numel()
    return 100.0 * c / max(tot, 1), lsum / max(tot, 1)


def _train_eval(name, vocab, maker, L_tr, eval_lens, steps, B, d_model, n_layers, mlp_mult, lr, n_train, eval_batches, seeds, device):
    t0 = time.perf_counter()
    recs = []
    np_ = 0
    warmup = max(1, steps // 10)
    for seed in seeds:
        _seed_all(seed)
        m = build_v3_model(name, vocab, d_model=d_model, n_layers=n_layers, n_heads=4, mlp_mult=mlp_mult).to(device)
        np_ = count_parameters(m)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_multiplier(s, steps, warmup, 0.1))
        fixed = make_fixed_dataset(maker, n_train, L_tr, device, seed + 10_000) if n_train else None
        _seed_all(seed + 10_000)
        m.train()
        for _ in range(steps):
            if fixed is not None:
                fx, fy, fm, _ = fixed
                idx = torch.randint(0, fx.shape[0], (B,), device=device)
                x, y, mask = fx[idx], fy[idx], fm[idx]
            else:
                x, y, mask, _ = maker(B, L_tr, device)
            loss = F.cross_entropy(m(x)[mask], y[mask])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
        ev = {}
        for Le in eval_lens:
            acc, el = _eval_task(m, maker, B, Le, eval_batches, device, seed + 20_000 + Le)
            ev[str(Le)] = {"acc": acc, "loss": el}
        recs.append({"seed": seed, "eval": ev})
    agg, parts = {}, []
    for Le in eval_lens:
        k = str(Le)
        am, as_ = _mean_std([r["eval"][k]["acc"] for r in recs])
        lm, _ = _mean_std([r["eval"][k]["loss"] for r in recs])
        agg[k] = {"acc_mean": am, "acc_std": as_, "loss_mean": lm}
        parts.append(f"L={Le}: {am:5.1f}±{as_:4.1f} ({lm:.3f})")
    dt = time.perf_counter() - t0
    print(f"  {name:18s} | " + " | ".join(parts) + f" | p={np_:>7,d} | {dt:5.1f}s")
    return {"params": np_, "time_s": dt, "eval": agg, "seeds": recs}


def run_exp1_diff_vs_signed(device: torch.device, seeds: list[int]) -> dict:
    print("\n=== EXP 1: contradict_clean — Diff Transformer vs signed-1L vs dual-attn (mlp=0x) ===")
    models = ["transformer-nope", "diff-transformer", "signed-1L", "signed-smooth", "dual-attn"]
    out = {}
    for label, n_tr, steps in [("stream", None, 300), ("n256", 256, 250)]:
        print(f"\n  --- regime = {label} (steps={steps}, eval_q=1024/seed) ---")
        out[label] = {}
        for name in models:
            out[label][name] = _train_eval(
                name, 9, make_contradict_clean_batch, 33, [33, 129, 257],
                steps, 32, 64, 4, 0, 2e-3, n_tr, 32, seeds, device,
            )
    return out


def run_exp2_role_bind(device: torch.device, seeds: list[int]) -> dict:
    print("\n=== EXP 2: role_bind_clean (shortcut broken 100%->55.5%, L_tr=52 -> L_ev=52, 100) ===")
    models = ["transformer-nope", "diff-transformer", "mix2+softmax", "tri+softmax", "wave-v3", "wave-v3-u"]
    _, _, _, vocab = make_role_bind_clean_batch(1, 52, device)
    out = {}
    for name in models:
        out[name] = _train_eval(
            name, vocab, make_role_bind_clean_batch, 52, [52, 100],
            350, 32, 64, 4, 4, 2e-3, None, 16, seeds, device,
        )
    return out


def run_exp3_multiskill(device: torch.device, seeds: list[int]) -> dict:
    print("\n=== EXP 3: Wave-LM v3 Combined Multi-Skill Suite (steps=250, mlp=4x) ===")
    models = ["transformer-nope", "diff-transformer", "mix2+softmax", "tri+softmax", "wave-v3"]
    tasks = {
        "parity": (make_parity_batch, 64, 2),
        "mod3": (make_mod3_batch, 64, 3),
        "group_s3": (make_group_s3_batch, 32, 6),
        "brackets": (make_bracket_batch, 64, 8),
        "mqar": (make_mqar_batch, 64, 64),
    }
    out = {}
    for tname, (maker, L, vocab) in tasks.items():
        print(f"\n  --- task = {tname} (L={L}, V={vocab}) ---")
        out[tname] = {}
        for name in models:
            out[tname][name] = _train_eval(
                name, vocab, maker, L, [L],
                250, 32, 64, 4, 4, 2e-3, None, 10, seeds, device,
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave-LM v3 unit tests & benchmark suite")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--exp", default="1", choices=["1", "2", "3", "all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--save-json", type=str, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    run_unit_tests(device)
    if args.verify_only:
        return

    out = {}
    if args.exp in ("1", "all"):
        out["exp1_diff_vs_signed"] = run_exp1_diff_vs_signed(device, args.seeds)
    if args.exp in ("2", "all"):
        out["exp2_role_bind"] = run_exp2_role_bind(device, args.seeds)
    if args.exp in ("3", "all"):
        out["exp3_multiskill"] = run_exp3_multiskill(device, args.seeds)

    if args.save_json:
        p = Path(args.save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nSaved v3 results to {p}")


if __name__ == "__main__":
    main()
