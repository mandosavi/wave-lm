# wave-lm

Research prototype testing **wave-based and complex-valued sequence mixers** against real-valued rotational hybrids and fused-SDPA Transformers.

## What's Inside

- [`RESEARCH_AND_BLUEPRINT.md`](RESEARCH_AND_BLUEPRINT.md) — Literature survey (2021–2026), theoretical/hardware limits, why major labs avoid end-to-end complex handoffs, and the 5-arm falsification plan.
- [`RESULTS.md`](RESULTS.md) — Experiment log starting with Run 1 (5-arm controlled causal ablation on `parity`, `mod3`, `brackets`, and `mqar`).
- [`wave_lm.py`](wave_lm.py) — Strictly-causal PyTorch prototype with both the 5-arm ablation suite (`real-scalar+softmax`, `real-rot+softmax`, `real-rot+sigmoid`, `cplx+csoftmax`, `cplx+pct`) and standalone architectures (`transformer`, `wave-fft`, `wave-scan`, `pct`, `hybrid`).
- [`benchmarks.py`](benchmarks.py) — Causality leak tests, parameter-parity checks, synthetic tasks, and latency/peak-VRAM scaling harness.
- [`requirements.txt`](requirements.txt) — Minimal dependencies (`torch>=2.2.0`).

## Run 1 Snapshot (CPU, `L=64`, 250 steps, ~190k params)

| Arm | `parity` | `mod3` | `brackets` | `mqar` |
| :--- | :---: | :---: | :---: | :---: |
| `real-scalar+softmax` | `56.48%` | `37.92%` | **`83.33%`** | **`12.70%`** |
| `real-rot+softmax` | `56.50%` | **`61.78%`** | `36.04%` | `2.70%` |
| `real-rot+sigmoid` | **`86.77%`** | `35.13%` | `70.36%` | `2.93%` |
| `cplx+csoftmax` | `59.51%` | `37.62%` | `66.04%` | `3.16%` |
| `cplx+pct` | **`87.87%`** | `40.71%` | `67.71%` | `3.05%` |

Early takeaway: removing softmax drives the `parity` jump (both sigmoid/PCT arms hit ~87–88%), while real `2×2` rotations already unlock `mod3` (`61.78%`) and positive scalar decay leads `brackets`/`mqar` under this short unscheduled run. See [`RESULTS.md`](RESULTS.md) for caveats and next steps.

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
