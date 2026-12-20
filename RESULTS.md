# Wave-LM Experiment Log

## Run 1 — 5-Arm Controlled Causal Ablation (CPU Baseline)

- **Date:** 2026-12-21
- **Command:** `benchmarks.py --suite ablation --task all --steps 250 --batch-size 32 --d-model 64 --n-layers 4 --device cpu`
- **Setup:** Single seed (`42`), constant `lr=2e-3`, AdamW (`wd=0.01`), `L_train=L_eval=64`, `3:1` recurrence:attention layout, parameter parity `~187k–195k` depending on vocab size.
- **Duration:** `11m 04s` on Intel i5-10210U CPU (`torch==2.16.0+cpu`).
- **Causality check:** All 10 architectures (5 ablation + 5 standalone) **PASSED** (`0.00e+00` leak on scans/attention; `4.77e-07` float rounding on zero-padded FFT after fixing `torch.complex(kr.float(), ki.float())`).

### Results (Held-Out Accuracy / Final Single-Batch Loss)

| Arm | `parity` *(chance 50%)* | `mod3` *(chance 33.3%)* | `brackets` *(chance 12.5%)* | `mqar` *(chance 3.1%)* |
| :--- | :---: | :---: | :---: | :---: |
| `real-scalar+softmax` *(Mamba-2-like)* | `56.48%` (`0.6056`) | `37.92%` (`1.0208`) | **`83.33%`** (`0.4215`) | **`12.70%`** (`3.1686`) |
| `real-rot+softmax` *(Mamba-3/CKDA-like)* | `56.50%` (`0.6173`) | **`61.78%`** (`0.9012`) | `36.04%` (`1.3417`) | `2.70%` (`3.4734`) |
| `real-rot+sigmoid` *(mandatory control)* | **`86.77%`** (`0.7629`) | `35.13%` (`1.4602`) | `70.36%` (`0.7487`) | `2.93%` (`3.4703`) |
| `cplx+csoftmax` *(complex + softmax)* | `59.51%` (`0.5760`) | `37.62%` (`1.0389`) | `66.04%` (`0.5921`) | `3.16%` (`3.4808`) |
| `cplx+pct` *(end-to-end complex PCT)* | **`87.87%`** (`0.3745`) | `40.71%` (`1.0332`) | `67.71%` (`0.4803`) | `3.05%` (`3.4820`) |

### Honest Takeaways
1. **The mandatory control arm paid off immediately.** On `parity`, the huge jump (`56–59%` → `87–88%`) came from **removing row-wise softmax** (non-competing L2-cosine sigmoid gating), *not* from complex phase algebra (`cplx+pct` beat `real-rot+sigmoid` by only `+1.10%` on a single seed, though with much lower final loss: `0.3745` vs. `0.7629`).
2. **Real `2×2` rotations already unlock `mod3`.** `real-rot+softmax` hit `61.78%` vs. `37.92%` for scalar decay — matching *Grazzi et al.* / *Mamba-3* / *CKDA*.
3. **Rotations hurt monotonic counting & early recall optimization.** `real-scalar+softmax` dominated `brackets` (`83.33%`) and was the only arm to break out of chance on `mqar` (`12.70%`) within 250 steps.
4. **Under-converged / noisy regime.** Constant `lr=2e-3` with no warmup/cosine decay caused visible late-training loss spikes (`real-rot+sigmoid` hit `0.7629` on `parity` despite `86.77%` acc, and `1.4602` on `mod3` > `ln(3)=1.099`). `mqar` needs significantly more steps (and/or warmup + cosine schedule) to separate final capability from optimization speed.

### Verdict vs. Falsification Bar
**Not yet falsified, but clearly pressured:** On this 1-seed / 250-step screen, `cplx+pct` did **not** beat `real-rot+softmax` on `mod3`, nor `real-scalar+softmax` on `brackets`/`mqar`, and only edged `real-rot+sigmoid` by `+1.10%` on `parity`. Do **not** scale complex-residual handoffs yet until a stabilized multi-seed run (with warmup + cosine LR + longer `mqar` steps) confirms whether `cplx+pct`'s cleaner loss curve translates into real gains.
