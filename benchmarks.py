"""
Causality verification, 5-arm controlled causal ablation suite, and
wall-clock + peak-VRAM scaling harness for Wave-LM.
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from wave_lm import ABLATION_ARMS, STANDALONE_MODELS, build_model, count_parameters


def _resolve_models(suite: str) -> list[str]:
    if suite == "ablation":
        return list(ABLATION_ARMS)
    if suite == "standalone":
        return list(STANDALONE_MODELS)
    return list(ABLATION_ARMS) + [m for m in STANDALONE_MODELS if m not in ABLATION_ARMS]


# ---------------------------------------------------------------------------
# 1. Strict causality test
# ---------------------------------------------------------------------------

def verify_causality(
    models: list[str],
    device: torch.device,
    d_model: int = 64,
    n_layers: int = 4,
    window_size: int | None = None,
) -> None:
    vocab_size = 64
    L = 37  # non-power-of-two length catches subtle FFT padding bugs
    cut = 19

    print("=== Strict Causality & Parameter Verification ===")
    for name in models:
        torch.manual_seed(0)
        model = build_model(
            name, vocab_size, d_model=d_model, n_layers=n_layers, window_size=window_size
        ).to(device).eval()
        x1 = torch.randint(0, vocab_size, (2, L), device=device)
        x2 = x1.clone()
        x2[:, cut:] = (x2[:, cut:] + 1) % vocab_size

        with torch.no_grad():
            y1 = model(x1)[:, :cut]
            y2 = model(x2)[:, :cut]
            max_diff = (y1 - y2).abs().max().item()

        status = "PASS" if max_diff < 1e-5 else "FAIL"
        print(f"  {name:20s} | params={count_parameters(model):>8,d} | max_future_leak={max_diff:.2e} [{status}]")
        if max_diff >= 1e-5:
            raise AssertionError(f"Causality leak detected in {name}: {max_diff}")


# ---------------------------------------------------------------------------
# 2. Synthetic task generators
# ---------------------------------------------------------------------------

def make_parity_batch(batch_size: int, seq_len: int, device: torch.device):
    """Input: bits in {0, 1}. Target: running XOR (parity mod 2)."""
    x = torch.randint(0, 2, (batch_size, seq_len), device=device)
    y = torch.cumsum(x, dim=1) % 2
    mask = torch.ones_like(y, dtype=torch.bool)
    return x, y, mask, 2


def make_mod3_batch(batch_size: int, seq_len: int, device: torch.device):
    """Input: tokens in {0, 1, 2}. Target: running sum mod 3."""
    x = torch.randint(0, 3, (batch_size, seq_len), device=device)
    y = torch.cumsum(x, dim=1) % 3
    mask = torch.ones_like(y, dtype=torch.bool)
    return x, y, mask, 3


def make_bracket_batch(batch_size: int, seq_len: int, device: torch.device, max_depth: int = 8):
    """Input: '('=0, ')'=1, 'x'=2. Target: clamped running nesting depth."""
    x = torch.randint(0, 3, (batch_size, seq_len), device=device)
    delta = torch.where(x == 0, 1, torch.where(x == 1, -1, 0))
    depths = []
    cur = torch.zeros(batch_size, dtype=torch.long, device=device)
    for t in range(seq_len):
        cur = torch.clamp(cur + delta[:, t], min=0, max=max_depth - 1)
        depths.append(cur)
    y = torch.stack(depths, dim=1)
    mask = torch.ones_like(y, dtype=torch.bool)
    return x, y, mask, max_depth


def make_mqar_batch(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    num_kv_pairs: int = 8,
    vocab_size: int = 64,
):
    """
    Multi-Query Associative Recall (Zoology-style).
    Layout: [k1, v1, k2, v2, ..., kM, vM, <filler>, q1, q2, ..., qM]
    Target: at each query position qi, predict the bound vi.
    """
    half = vocab_size // 2
    assert num_kv_pairs * 3 <= seq_len, "seq_len too short for num_kv_pairs"
    x = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
    y = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)

    for b in range(batch_size):
        keys = torch.randperm(half - 1, device=device)[:num_kv_pairs] + 1
        vals = torch.randint(half, vocab_size, (num_kv_pairs,), device=device)
        x[b, 0 : 2 * num_kv_pairs : 2] = keys
        x[b, 1 : 2 * num_kv_pairs : 2] = vals
        perm = torch.randperm(num_kv_pairs, device=device)
        q_start = seq_len - num_kv_pairs
        x[b, q_start:] = keys[perm]
        y[b, q_start:] = vals[perm]
        mask[b, q_start:] = True

    return x, y, mask, vocab_size


TASKS = {
    "parity": (make_parity_batch, 64, 2),
    "mod3": (make_mod3_batch, 64, 3),
    "brackets": (make_bracket_batch, 64, 8),
    "mqar": (make_mqar_batch, 64, 64),
}


def run_task(
    task: str,
    models: list[str],
    device: torch.device,
    steps: int = 300,
    batch_size: int = 32,
    d_model: int = 64,
    n_layers: int = 4,
    lr: float = 2e-3,
    seq_len: int | None = None,
    window_size: int | None = None,
    eval_len: int | None = None,
) -> None:
    maker, default_len, vocab_size = TASKS[task]
    L_train = seq_len or default_len
    L_eval = eval_len or L_train
    print(f"\n=== Task: {task} (L_train={L_train}, L_eval={L_eval}, steps={steps}, device={device}) ===")

    for name in models:
        torch.manual_seed(42)
        model = build_model(
            name, vocab_size, d_model=d_model, n_layers=n_layers, window_size=window_size
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

        model.train()
        t0 = time.perf_counter()
        last_loss = 0.0
        for _ in range(steps):
            x, y, mask, _ = maker(batch_size, L_train, device)
            logits = model(x)
            loss = F.cross_entropy(logits[mask], y[mask])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = loss.item()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for _ in range(10):
                x, y, mask, _ = maker(batch_size, L_eval, device)
                pred = model(x).argmax(dim=-1)
                correct += (pred[mask] == y[mask]).sum().item()
                total += mask.sum().item()

        dt = time.perf_counter() - t0
        acc = 100.0 * correct / max(total, 1)
        print(
            f"  {name:20s} | acc={acc:6.2f}% | last_loss={last_loss:.4f} | "
            f"params={count_parameters(model):>7,d} | time={dt:5.1f}s"
        )


# ---------------------------------------------------------------------------
# 3. Latency & peak VRAM scaling benchmark
# ---------------------------------------------------------------------------

def run_scaling(
    models: list[str],
    lengths: list[int],
    device: torch.device,
    batch_size: int = 4,
    d_model: int = 128,
    n_layers: int = 4,
    iters: int = 10,
    window_size: int | None = 128,
) -> None:
    vocab_size = 32000
    print(f"\n=== Scaling Benchmark (B={batch_size}, d={d_model}, layers={n_layers}, device={device}) ===")
    for L in lengths:
        print(f"\n  --- L = {L} ---")
        for name in models:
            try:
                model = build_model(
                    name, vocab_size, d_model=d_model, n_layers=n_layers, window_size=window_size
                ).to(device)
                x = torch.randint(0, vocab_size, (batch_size, L), device=device)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)

                for _ in range(2):
                    out = model(x)
                    out.sum().backward()
                    model.zero_grad(set_to_none=True)

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    out = model(x)
                    out.sum().backward()
                    model.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ms = 1000.0 * (time.perf_counter() - t0) / iters
                tok_s = (batch_size * L) / (ms / 1000.0)
                mem = (
                    f"{torch.cuda.max_memory_allocated(device) / (1024**2):7.1f} MB"
                    if device.type == "cuda"
                    else "   n/a   "
                )
                print(f"    {name:20s} | {ms:7.2f} ms/step | {tok_s:9.0f} tok/s | peak_vram={mem}")
                del model, x, out
            except RuntimeError as exc:
                print(f"    {name:20s} | FAILED ({type(exc).__name__}: {str(exc).splitlines()[0]})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave-LM 5-arm ablation & benchmark suite")
    parser.add_argument("--suite", default="ablation", choices=["ablation", "standalone", "all"])
    parser.add_argument("--verify-only", action="store_true", help="Only run causality checks")
    parser.add_argument("--task", default="all", choices=["all", "parity", "mod3", "brackets", "mqar"])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--eval-len", type=int, default=None, help="Optional longer eval length (length extrapolation)")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--scale", action="store_true", help="Run latency/VRAM scaling benchmark")
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    models = _resolve_models(args.suite)
    verify_causality(models, device, d_model=args.d_model, n_layers=args.n_layers, window_size=args.window_size)

    if args.verify_only:
        return

    if args.scale:
        run_scaling(models, args.lengths, device, d_model=max(args.d_model, 128), n_layers=args.n_layers)
        return

    tasks = list(TASKS.keys()) if args.task == "all" else [args.task]
    for task in tasks:
        run_task(
            task,
            models,
            device,
            steps=args.steps,
            batch_size=args.batch_size,
            d_model=args.d_model,
            n_layers=args.n_layers,
            lr=args.lr,
            seq_len=args.seq_len,
            eval_len=args.eval_len,
            window_size=args.window_size,
        )


if __name__ == "__main__":
    main()
