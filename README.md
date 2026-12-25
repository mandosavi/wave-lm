# wave-lm

> **Core Research Question**
>
> *"Can wave-space superposition, phase interference, binding, and norm-preserving dynamics do rule-learning, low-data generalization, contradiction cancellation, and iterative thinking that point-based Transformers can't?"*

This project is **not** trying to build a better chatbot — standard Transformers already excel at that. It is an experimental lab exploring **quantum analogies for language**: moving from a **particle** view (discrete tokens as static points collapsed early via softmax) to a **wave** view (superposed states, relative phase interference, role-filler binding, and norm-preserving evolution).

## What's Inside

- [`wave_v3.py`](wave_v3.py) & [`bench_v3.py`](bench_v3.py) — **Wave-LM v3 (`Tri-Algebraic Hybrid`)**: real stream, exact-parity 3-way `scalar + U(1) + SU(2)` unit-quaternion scan, `DiffTransformerAttention` baseline, `Signed1LAttention`, and `DualHeadAttention`.
- [`NEXT_ARCHITECTURE_PLAN.md`](NEXT_ARCHITECTURE_PLAN.md) — Post-audit distilled v3 plan (`Tri-Algebraic Hybrid`): keep/retire scorecard after independent Hydrogen XHigh audit + Round 2 confirmations.
- [`WAVE_LM_V2_PLAN.md`](WAVE_LM_V2_PLAN.md) — Active v2 research plan: covering all 5+1 capability axes (low-data rule learning, extreme extrapolation, binding, interference/cancellation, iterative wave thinking), Track A (`GHRR` + phase transport) & Track B (`AKOrN`/Kuramoto settling), mandatory real controls, and kill/pivot criteria.
- [`RESEARCH_AND_BLUEPRINT.md`](RESEARCH_AND_BLUEPRINT.md) — Literature survey (2013–2026: QLM/CNM, DisCoCat, GHRR, AKOrN, LinOSS, PCT, Mamba-3, CKDA, Dynamic Wave), theoretical/hardware limits, and the controlled ablation plan.
- [`RESULTS.md`](RESULTS.md) — Experiment log (Runs 1 & 2 completed on CPU; Run 2 used 3 seeds, cosine LR + warmup, and 50/50 mixed-channel recurrence).
- [`wave_lm.py`](wave_lm.py) — Strictly-causal PyTorch prototype: 5-arm ablation suite, 3 mixed-channel arms (`real-mix+softmax`, `real-mix+sigmoid`, `cplx-mix+pct`), and standalone baselines (`transformer`, `wave-fft`, `wave-scan`, `pct`, `hybrid`).
- [`benchmarks.py`](benchmarks.py) — Causality leak tests, parameter-parity checks, warmup + cosine LR decay, deterministic per-seed streams, multi-seed mean±std, JSON export, and latency/peak-VRAM scaling harness.
- [`colab_wave_lm_benchmarks.ipynb`](colab_wave_lm_benchmarks.ipynb) — Ready-to-upload Colab GPU notebook (longer `mqar`, `L_eval=256` extrapolation, TinyStories BPB/PPL, fused-SDPA scaling).
- [`runs/`](runs) — Saved per-seed JSON outputs from Run 2.
- [`requirements.txt`](requirements.txt) — Minimal dependencies (`torch>=2.2.0`).

## Run 2 Snapshot (3 Seeds, Cosine LR + Warmup, `L=64`, 250 steps, ~195k params)

| Arm | `parity` *(50%)* | `mod3` *(33.3%)* | `brackets` *(12.5%)* | `mqar` *(3.1%)* |
| :--- | :---: | :---: | :---: | :---: |
| `real-scalar+softmax` | `57.63% ± 1.17%` | `46.65% ± 13.89%` | `90.14% ± 2.52%` | `3.92% ± 1.42%` |
| `real-rot+softmax` | `77.60% ± 5.69%` | `40.80% ± 3.67%` | `84.00% ± 4.22%` | `2.97% ± 0.29%` |
| `real-rot+sigmoid` | `87.44% ± 6.55%` | `49.10% ± 11.18%` | `82.36% ± 5.05%` | `3.24% ± 0.48%` |
| `cplx+pct` | `88.08% ± 5.89%` | `37.27% ± 0.94%` | `88.59% ± 3.39%` | `3.29% ± 0.36%` |
| **`real-mix+softmax`** | **`92.58% ± 6.90%`** | **`53.22% ± 12.11%`** | `90.61% ± 2.18%` | `6.85% ± 6.36%` |
| **`real-mix+sigmoid`** | **`92.89% ± 5.12%`** | `50.21% ± 11.06%` | **`93.22% ± 1.06%`** | `6.67% ± 5.77%` |
| **`cplx-mix+pct`** | `90.74% ± 6.41%` | `44.58% ± 5.90%` | `90.73% ± 1.46%` | **`10.31% ± 6.00%`** |

Key lesson so far: **50/50 mixed-channel recurrence swept 12-for-12**, while our current `cplx-mix+pct` is still a "complex-wrapped Transformer" (it drops `Im(<q, k*>)`, keeps a big real MLP, and has no role-filler binding or unitary test-time iteration). Next step: move from pure perplexity/accuracy checks toward testing **true phase transport, non-commutative binding (HRR/GHRR), contradiction cancellation, sample efficiency, and iterative wave thinking (AKOrN-style)**. See [`RESULTS.md`](RESULTS.md) for details.

## Quickstart (CPU)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu

# 1. Verify strict causality & parameter counts
python benchmarks.py --suite all --verify-only --device cpu

# 2. Run the 5-arm causal ablation
python benchmarks.py --suite ablation --task all --steps 250 --device cpu

# 3. GPU scaling vs. fused SDPA (run on CUDA, e.g. Google Colab)
python benchmarks.py --suite ablation --scale --lengths 512 1024 2048 4096
```
