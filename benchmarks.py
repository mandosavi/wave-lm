"""
Causality verification, 5-arm controlled causal ablation suite, and
wall-clock + peak-VRAM scaling harness for Wave-LM.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from wave_lm import ABLATION_ARMS, MIXED_ARMS, STANDALONE_MODELS, build_model, count_parameters


def _resolve_models(suite: str, explicit_models: list[str] | None = None) -> list[str]:
    if explicit_models:
        return list(explicit_models)
    if suite == "ablation":
        return list(ABLATION_ARMS)
    if suite == "mixed":
        return list(MIXED_ARMS)
    if suite == "full-ablation":
        return list(ABLATION_ARMS) + list(MIXED_ARMS)
    if suite == "standalone":
        return list(STANDALONE_MODELS)
    combined = list(ABLATION_ARMS) + list(MIXED_ARMS) + list(STANDALONE_MODELS)
    return list(dict.fromkeys(combined))


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return 1.0
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def _mean_std(values: list[float]) -> tuple[float, float]:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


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
    weight_decay: float = 0.01,
    schedule: str = "cosine",
    warmup_ratio: float = 0.1,
    min_lr_ratio: float = 0.1,
    seeds: list[int] | None = None,
    eval_batches: int = 10,
    smooth_window: int | None = None,
    seq_len: int | None = None,
    window_size: int | None = None,
    eval_len: int | None = None,
) -> dict:
    maker, default_len, vocab_size = TASKS[task]
    L_train = seq_len or default_len
    L_eval = eval_len or L_train
    run_seeds = seeds if seeds else [42]
    warmup_steps = int(round(warmup_ratio * steps)) if schedule == "cosine" else 0
    if schedule == "cosine" and warmup_ratio > 0 and warmup_steps == 0 and steps > 1:
        warmup_steps = 1
    tail_k = smooth_window if smooth_window is not None else max(1, min(25, steps // 10 or 1))

    sched_desc = (
        f"cosine(warmup={warmup_steps}, min={lr * min_lr_ratio:.1e})"
        if schedule == "cosine"
        else "constant"
    )
    print(
        f"\n=== Task: {task} (L_train={L_train}, L_eval={L_eval}, steps={steps}, "
        f"lr={lr:.1e}, {sched_desc}, seeds={run_seeds}, device={device}) ==="
    )

    task_results: dict[str, dict] = {}
    for name in models:
        seed_metrics: list[dict] = []
        n_params = 0
        t_arm = time.perf_counter()

        for seed in run_seeds:
            _seed_all(seed)
            model = build_model(
                name, vocab_size, d_model=d_model, n_layers=n_layers, window_size=window_size
            ).to(device)
            n_params = count_parameters(model)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = (
                torch.optim.lr_scheduler.LambdaLR(
                    opt,
                    lr_lambda=lambda s: _lr_multiplier(s, steps, warmup_steps, min_lr_ratio),
                )
                if schedule == "cosine"
                else None
            )

            # Deterministic train stream so every arm sees identical batches per seed
            _seed_all(seed + 10_000)
            model.train()
            t0 = time.perf_counter()
            recent_losses: list[float] = []
            for _ in range(steps):
                x, y, mask, _ = maker(batch_size, L_train, device)
                logits = model(x)
                loss = F.cross_entropy(logits[mask], y[mask])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if scheduler is not None:
                    scheduler.step()
                recent_losses.append(loss.item())
                if len(recent_losses) > tail_k:
                    recent_losses.pop(0)

            train_loss = statistics.fmean(recent_losses)

            # Deterministic held-out eval stream
            _seed_all(seed + 20_000)
            model.eval()
            correct = 0
            total = 0
            eval_loss_sum = 0.0
            with torch.no_grad():
                for _ in range(eval_batches):
                    x, y, mask, _ = maker(batch_size, L_eval, device)
                    logits = model(x)
                    logits_m = logits[mask]
                    y_m = y[mask]
                    eval_loss_sum += F.cross_entropy(logits_m, y_m, reduction="sum").item()
                    correct += (logits_m.argmax(dim=-1) == y_m).sum().item()
                    total += y_m.numel()

            dt = time.perf_counter() - t0
            acc = 100.0 * correct / max(total, 1)
            eval_loss = eval_loss_sum / max(total, 1)
            seed_metrics.append(
                {
                    "seed": seed,
                    "acc": acc,
                    "eval_loss": eval_loss,
                    "train_loss": train_loss,
                    "time_s": dt,
                }
            )

        acc_m, acc_s = _mean_std([m["acc"] for m in seed_metrics])
        eloss_m, eloss_s = _mean_std([m["eval_loss"] for m in seed_metrics])
        tloss_m, tloss_s = _mean_std([m["train_loss"] for m in seed_metrics])
        total_dt = time.perf_counter() - t_arm

        if len(run_seeds) > 1:
            print(
                f"  {name:20s} | acc={acc_m:6.2f}%±{acc_s:4.2f} | "
                f"eval_loss={eloss_m:.4f}±{eloss_s:.4f} | "
                f"train_loss={tloss_m:.4f}±{tloss_s:.4f} | "
                f"params={n_params:>7,d} | time={total_dt:5.1f}s"
            )
        else:
            print(
                f"  {name:20s} | acc={acc_m:6.2f}% | "
                f"eval_loss={eloss_m:.4f} | "
                f"train_loss={tloss_m:.4f} | "
                f"params={n_params:>7,d} | time={total_dt:5.1f}s"
            )

        task_results[name] = {
            "params": n_params,
            "acc_mean": acc_m,
            "acc_std": acc_s,
            "eval_loss_mean": eloss_m,
            "eval_loss_std": eloss_s,
            "train_loss_mean": tloss_m,
            "train_loss_std": tloss_s,
            "time_s": total_dt,
            "seeds": seed_metrics,
        }

    return {
        "config": {
            "task": task,
            "L_train": L_train,
            "L_eval": L_eval,
            "steps": steps,
            "batch_size": batch_size,
            "d_model": d_model,
            "n_layers": n_layers,
            "lr": lr,
            "weight_decay": weight_decay,
            "schedule": schedule,
            "warmup_steps": warmup_steps,
            "min_lr_ratio": min_lr_ratio,
            "smooth_window": tail_k,
            "eval_batches": eval_batches,
            "seeds": run_seeds,
            "window_size": window_size,
        },
        "models": task_results,
    }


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
    parser = argparse.ArgumentParser(description="Wave-LM controlled ablation & benchmark suite")
    parser.add_argument(
        "--suite",
        default="ablation",
        choices=["ablation", "mixed", "full-ablation", "standalone", "all"],
    )
    parser.add_argument("--models", nargs="+", default=None, help="Explicit model list (overrides --suite)")
    parser.add_argument("--verify-only", action="store_true", help="Only run causality checks")
    parser.add_argument("--task", default="all", choices=["all", "parity", "mod3", "brackets", "mqar"])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--eval-len", type=int, default=None, help="Optional longer eval length (length extrapolation)")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--schedule", default="cosine", choices=["cosine", "constant"])
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--smooth-window", type=int, default=None)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--save-json", type=str, default=None, help="Write structured results to JSON path")
    parser.add_argument("--scale", action="store_true", help="Run latency/VRAM scaling benchmark")
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    models = _resolve_models(args.suite, args.models)
    verify_causality(models, device, d_model=args.d_model, n_layers=args.n_layers, window_size=args.window_size)

    if args.verify_only:
        return

    if args.scale:
        run_scaling(models, args.lengths, device, d_model=max(args.d_model, 128), n_layers=args.n_layers)
        return

    tasks = list(TASKS.keys()) if args.task == "all" else [args.task]
    all_results: dict[str, dict] = {}
    for task in tasks:
        all_results[task] = run_task(
            task,
            models,
            device,
            steps=args.steps,
            batch_size=args.batch_size,
            d_model=args.d_model,
            n_layers=args.n_layers,
            lr=args.lr,
            weight_decay=args.weight_decay,
            schedule=args.schedule,
            warmup_ratio=args.warmup_ratio,
            min_lr_ratio=args.min_lr_ratio,
            seeds=args.seeds,
            eval_batches=args.eval_batches,
            smooth_window=args.smooth_window,
            seq_len=args.seq_len,
            eval_len=args.eval_len,
            window_size=args.window_size,
        )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(all_results, indent=2) + "\n")
        print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
