# wave-lm — Project Context

Research prototype testing **wave-based / complex-valued sequence mixers** against real-valued rotational hybrids and fused-SDPA Transformers.

## Key Files
- `RESEARCH_AND_BLUEPRINT.md` — 2021–2026 literature survey (LinOSS, Dynamic Wave `2610.39854`, Hioki PCT `2605.10123` / PCR `2609.22415`, Mamba-3 `2603.15569`, CKDA `2609.24797`, Megalodon `2404.08801`, Flash STU, WaveletGPT, Grazzi et al. `2411.12537`), hardware/math limits, and the 5-arm falsification plan.
- `RESULTS.md` — Experiment log (Runs 1 & 2 completed).
- `wave_lm.py` — Strictly-causal PyTorch implementation of:
  - 5-arm controlled ablation (`real-scalar+softmax`, `real-rot+softmax`, `real-rot+sigmoid`, `cplx+csoftmax`, `cplx+pct`) with ~195k matched params (3:1 recurrence:attention, `k=4` local causal conv, real-paired `(re, im)` tensors).
  - 3 mixed-channel (50% positive scalar decay / 50% rotational) ablation arms (`real-mix+softmax`, `real-mix+sigmoid`, `cplx-mix+pct`) with exact parameter parity against their pure counterparts.
  - Standalone models (`transformer`, `wave-fft`, `wave-scan`, `pct`, `hybrid`).
- `benchmarks.py` — Causality leak tests, parameter-parity checks, warmup + cosine LR decay, deterministic per-seed train/eval streams, exact eval loss + trailing smoothed train loss, multi-seed mean±std (`--seeds`), `--suite mixed|full-ablation`, `--models`, JSON export (`--save-json`), and latency/VRAM scaling runner.
- `colab_wave_lm_benchmarks.ipynb` — Ready-to-upload Colab GPU notebook covering longer multi-seed `mqar` (`L=64, M=8` and `L=128, M=16`, 1500 steps), length extrapolation (`L_train=64 → L_eval=64,128,256`), TinyStories byte-level BPB/PPL (optional GPT-2 BPE toggle), and fused-SDPA scaling (`L=512..4096`).
- `runs/run2_{parity,mod3,brackets,mqar}.json` — Structured per-seed outputs from Run 2.

## Local Environment & Constraints
- **Python venv:** `/home/mandosavi/Work/wave-lm/.venv` (`uv`, Python `3.12.16`, **`torch==2.16.0+cpu`**).
- **Hardware:** Intel i5-10210U (4C/8T), 11 GiB RAM, **~11 GB free disk on `/` (96% full)**, NVIDIA **GeForce MX130 (`sm_50` Maxwell, 2 GB VRAM)** — no Tensor Cores, FlashAttention, Triton, or BF16. Modern `cu128`/CUDA-13 PyTorch wheels dropped `sm_50`.
- **Workflow:** Run small synthetic ablations locally on CPU; use **Google Colab** for CUDA/fused-SDPA scaling, longer `mqar`, and TinyStories perplexity.
- **Git / GitHub:** Branch `main`, remote `origin` = `git@github.com:mandosavi/wave-lm.git` (public repo, GPG-signed commits). Keep `.venv/` and `__pycache__/` untracked.

## Current Research State (Run 2 Summary)
- All 13 models passed strict causality (`0.00e+00` leak on scans/attention; `4.77e-07` on zero-padded FFT), and both mixed scans match explicit sequential loops to `≤ 4.77e-07` with exact parameter parity.
- **Run 2 (3 seeds `42, 123, 456`, 250 steps, cosine LR + 10% warmup, `43m 38s` CPU):**
  - **50/50 mixed-channel recurrence swept 12-for-12** (all 3 families × all 4 tasks improved in both mean acc and `eval_loss`).
  - `parity`: `real-mix+sigmoid` `92.89% ± 5.12%` (`0.1785`), `real-mix+softmax` `92.58% ± 6.90%` (`0.1843`), `cplx-mix+pct` `90.74% ± 6.41%` (`0.2033`) vs. pure `cplx+pct` `88.08%`, `real-rot+sigmoid` `87.44%`, `real-rot+softmax` `77.60%`, `real-scalar+softmax` `57.63%`.
  - `mod3`: `real-mix+softmax` `53.22% ± 12.11%` (`0.8537`), `real-mix+sigmoid` `50.21% ± 11.06%` (`0.9045`), `cplx-mix+pct` `44.58% ± 5.90%` (`0.9463`) vs. pure `real-rot+sigmoid` `49.10%`, `real-scalar+softmax` `46.65%`, `real-rot+softmax` `40.80%`, `cplx+pct` `37.27%`.
  - `brackets`: `real-mix+sigmoid` `93.22% ± 1.06%` (`0.2231`), `cplx-mix+pct` `90.73% ± 1.46%` (`0.3132`), `real-mix+softmax` `90.61% ± 2.18%` (`0.2785`) vs. pure `real-scalar+softmax` `90.14%`, `cplx+pct` `88.59%`, `real-rot+softmax` `84.00%`, `real-rot+sigmoid` `82.36%`.
  - `mqar` (still under-trained at 250 steps): `cplx-mix+pct` `10.31% ± 6.00%` (`2/3` seeds broke out) vs. `real-mix+softmax` `6.85% ± 6.36%` (`1/3`), `real-mix+sigmoid` `6.67% ± 5.77%` (`1/3`), pure arms `2.97–3.92%` (`0/3`).
- **Falsification bar:** Mixed-channel is validated as the default recurrence. End-to-end complex (`cplx-mix+pct`) still lost to real mixed hybrids on `parity`, `mod3`, and `brackets`; the only open lead is early `mqar` breakout (`2/3` vs `1/3` seeds), which must be settled on GPU.

## Immediate Next Steps
1. Commit & push local changes (`wave_lm.py`, `benchmarks.py`, `RESULTS.md`, `colab_wave_lm_benchmarks.ipynb`, `runs/`) so Colab clones the Run 2 code cleanly.
2. Run `colab_wave_lm_benchmarks.ipynb` on a Colab GPU (T4/L4/A100) for longer `mqar`, `L_eval=256` extrapolation, TinyStories BPB/PPL, and fused-SDPA scaling.
3. Log Run 3 GPU results in `RESULTS.md` and decide whether to keep or retire the complex residual stream (`cplx-mix+pct`).
