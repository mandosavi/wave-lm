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

---

## Run 2 — Stabilized Multi-Seed + 50/50 Mixed-Channel Ablation (CPU)

- **Date:** 2026-12-21
- **Setup:** 3 seeds (`42`, `123`, `456`), `steps=250`, `batch_size=32`, `d_model=64`, `n_layers=4`, `lr=2e-3` with **linear warmup (25 steps, 10%) + cosine decay to `2e-4` (10%)**, AdamW (`wd=0.01`), `L_train=L_eval=64`, `3:1` recurrence:attention layout, deterministic per-seed train & eval streams (all arms see identical batches per seed), `eval_batches=10` (exact token-weighted held-out eval loss), trailing `25`-step smoothed train loss.
- **Duration:** `43m 38s` total across 4 tasks (`parity` `11m 20s`, `mod3` `11m 43s`, `brackets` `10m 14s`, `mqar` `10m 21s`) on Intel i5-10210U CPU (`torch==2.16.0+cpu`). Raw JSON outputs saved in `runs/run2_{parity,mod3,brackets,mqar}.json`.
- **Verification:** All 13 models (5 ablation + 3 mixed + 5 standalone) passed strict causality (`0.00e+00` leak on all scans/attention; `4.77e-07` float rounding on zero-padded FFT). Both mixed scans (`RealMixedScan`, `MixedComplexWaveScan`) match explicit sequential recurrence loops to `≤ 4.77e-07` with exact parameter parity against their pure counterparts (`195,520` / `195,528` / `195,240` at vocab `64`).
- **Omitted arm:** `cplx+csoftmax` skipped in Run 2 to stay within CPU budget after Run 1 showed it trailed `cplx+pct` and `real-rot+softmax`.

### Results (3-Seed Mean ± Std: Held-Out Accuracy / Eval Loss)

| Arm | `parity` *(chance 50%)* | `mod3` *(chance 33.3%)* | `brackets` *(chance 12.5%)* | `mqar` *(chance 3.1%)* |
| :--- | :---: | :---: | :---: | :---: |
| `real-scalar+softmax` *(pure scalar)* | `57.63% ± 1.17%` (`0.5932`) | `46.65% ± 13.89%` (`0.9003`) | `90.14% ± 2.52%` (`0.2992`) | `3.92% ± 1.42%` (`3.4635`) |
| `real-rot+softmax` *(pure rot)* | `77.60% ± 5.69%` (`0.4756`) | `40.80% ± 3.67%` (`0.9846`) | `84.00% ± 4.22%` (`0.4662`) | `2.97% ± 0.29%` (`3.4703`) |
| `real-rot+sigmoid` *(pure rot control)* | `87.44% ± 6.55%` (`0.2604`) | `49.10% ± 11.18%` (`0.9424`) | `82.36% ± 5.05%` (`0.5119`) | `3.24% ± 0.48%` (`3.4683`) |
| `cplx+pct` *(pure complex)* | `88.08% ± 5.89%` (`0.2577`) | `37.27% ± 0.94%` (`1.0394`) | `88.59% ± 3.39%` (`0.3891`) | `3.29% ± 0.36%` (`3.4700`) |
| **`real-mix+softmax`** *(50/50 real)* | **`92.58% ± 6.90%`** (`0.1843`) | **`53.22% ± 12.11%`** (**`0.8537`**) | `90.61% ± 2.18%` (`0.2785`) | `6.85% ± 6.36%` (`3.3456`) |
| **`real-mix+sigmoid`** *(50/50 real)* | **`92.89% ± 5.12%`** (**`0.1785`**) | `50.21% ± 11.06%` (`0.9045`) | **`93.22% ± 1.06%`** (**`0.2231`**) | `6.67% ± 5.77%` (`3.3547`) |
| **`cplx-mix+pct`** *(50/50 complex)* | `90.74% ± 6.41%` (`0.2033`) | `44.58% ± 5.90%` (`0.9463`) | `90.73% ± 1.46%` (`0.3132`) | **`10.31% ± 6.00%`** (**`3.2254`**) |

### Key Breakout Rates (Per-Seed Context)
- **`parity`:** All three mixed arms peaked near `97–98%` on their best seed (`real-mix+sigmoid` `98.40%` on seed `456`; `cplx-mix+pct` `98.13%` on seed `42`; `real-mix+softmax` `96.79%` on seed `42`).
- **`mod3`:** `250` steps sits right at the breakout threshold — `0/3` seeds of `cplx+pct` escaped `~38%`, while `2/3` seeds broke out for every mixed arm (peaks: `real-mix+softmax` `62.57%`, `real-mix+sigmoid` `60.58%`, `cplx-mix+pct` `48.35%`).
- **`brackets`:** Mixed arms improved **both** mean accuracy and seed stability (`real-mix+sigmoid` cut std from `5.05% → 1.06%` and beat pure `real-scalar+softmax` by `+3.08%`).
- **`mqar`:** Still near the breakout boundary at `250` steps (`ln(32)=3.4657`): `0/3` pure arms broke above `6%`, whereas `1/3` seeds broke out for `real-mix+softmax` (`14.18%`) and `real-mix+sigmoid` (`13.32%`), and **`2/3` seeds broke out for `cplx-mix+pct` (`14.49%`, `13.01%`, `3.44%`)**.

### Honest Takeaways
1. **50/50 mixed-channel recurrence was a unanimous 12-for-12 win (3 families × 4 tasks).** Replacing pure scalar/rotational scans with parameter-matched 50% positive scalar decay + 50% rotational channels improved mean accuracy and lowered `eval_loss` in **every single family on every single task** — including `parity` (`+2.7%` to `+15.0%`), `mod3` (`+1.1%` to `+12.4%`), `brackets` (`+2.1%` to `+10.9%`), and `mqar` (`+3.4%` to `+7.0%`). Even pure `real-scalar+softmax` was beaten by all mixed arms on `parity`, `brackets`, and `mqar`, and by both real mixed arms on `mod3`.
2. **Warmup + cosine LR eliminated Run 1's instability and exposed single-seed noise.** `real-rot+sigmoid` dropped from `0.7629` (single-batch spike) to `0.2604` eval loss on `parity` and `1.4602 → 0.9424` on `mod3`. `real-rot+softmax` jumped `+21.1%` on `parity` (`56.50% → 77.60%`) but regressed on `mod3` (`61.78%` single-seed outlier → `40.80% ± 3.67%`).
3. **Pure complex (`cplx+pct`) gave no advantage over pure real (`real-rot+sigmoid`).** Under stabilized 3-seed training, `cplx+pct` essentially tied `real-rot+sigmoid` on `parity` (`88.08%` vs. `87.44%`) and `mqar` (`3.29%` vs. `3.24%`), edged it on `brackets` (`88.59%` vs. `82.36%`, though still below `real-scalar+softmax` `90.14%`), and trailed badly on `mod3` (`37.27%` vs. `49.10%`).
4. **Mixed-channel narrows the falsification test to one decisive GPU experiment (`mqar` & real LM).** Real mixed hybrids (`real-mix+sigmoid`, `real-mix+softmax`) beat `cplx-mix+pct` on `parity` (`92.89%`/`92.58%` vs. `90.74%`), `mod3` (`53.22%`/`50.21%` vs. `44.58%`), and `brackets` (`93.22%` vs. `90.73%`), while `cplx-mix+pct` led early `mqar` breakout (`2/3` seeds, `10.31%` vs. `6.85%`/`6.67%`).

### Updated Verdict vs. Falsification Bar
- **Mixed-channel recurrence (`real-mix+softmax` / `real-mix+sigmoid`):** **Strongly validated — adopt as the new default recurrence** in all subsequent experiments.
- **End-to-end complex residual handoff (`cplx-mix+pct`):** **Still unproven / not yet passing the bar on state tracking.** It lost to real mixed hybrids on 3 of 4 tasks (`parity`, `mod3`, `brackets`); the one interesting lead (`2/3` vs `1/3` early `mqar` breakouts) needs a **longer multi-seed `mqar` run (`1000–2000` steps) + `L_eval=256` extrapolation + TinyStories perplexity on Colab GPU** before deciding whether to keep or retire the complex residual stream.
