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

---

## Wave-LM v2 — Stage 1 & Initial Stage 2 Screen (Tracks A & B, CPU)

- **Date:** 2026-12-25
- **Code:** `wave_v2.py`, `tasks_v2.py`, `bench_v2.py` (v1 `wave_lm.py` and `benchmarks.py` kept frozen).
- **Unit test gate (all PASSED):**
  - Strict causality across all 6 causal Track A & baseline models: `0.00e+00` leak.
  - `GHRR U(2)` Cayley transform: `unitarity_err=1.79e-07`, `noncomm=1.567` (vs. `HRR U(1)` `comm_err=0.00e+00`).
  - `mat2_assoc_scan` vs. explicit sequential `2×2` complex loop: `2.38e-07`.
  - `KuramotoWaveBlock` sphere norm drift after `K=64` steps: `5.96e-07`.
  - `PhaseTransportAttention` destructive cancellation (`Δφ = π`): `0.00e+00`.

### 1. Track A — Signed Cancellation (`contradict`, 3 seeds `42, 123, 456`)

**A. Streaming (`L_train=L_eval=33`, `steps=300`, `mlp=1x`, `runs/v2_tracka_contradict.json`):**

| Arm | Accuracy (mean ± std) | `eval_loss` | Params |
| :--- | :---: | :---: | :---: |
| **`track-a-phase`** *(full `⟨q, k*⟩` + `v · e^{iΔφ}`)* | **`98.35% ± 0.80%`** | **`0.080`** | `100,288` |
| `transformer` *(RoPE softmax)* | `97.31% ± 0.40%` | `0.117` | `100,544` |
| `track-a-hrr` *(comm. `U(1)` + phase)* | `95.75% ± 2.41%` | `0.166` | `113,704` |
| `real-mix+sigmoid` *(real cosine gate `∈ [0,1]`)* | `94.97% ± 1.77%` | `0.178` | `89,416` |
| `real-mix+softmax` *(Run 2 champ)* | `94.10% ± 1.31%` | `0.173` | `89,408` |
| `track-a-ghrr` *(non-comm. `U(2)` + phase)* | `92.71% ± 2.48%` | `0.236` | `104,728` |

**B. Hard stress test — Zero MLP (`mlp=0x`), Low Data (`n_train=256`), `4×` Extrapolation (`L_train=33 → L_eval=129`, `steps=250`, `runs/v2_contradict_{lowdata_extrap,signed_control}.json`):**

| Arm | Accuracy (mean ± std) | `eval_loss` | Params | What It Isolates |
| :--- | :---: | :---: | :---: | :--- |
| `real-mix+sigmoid` *(gate `∈ [0,1]`)* | `50.61% ± 1.48%` | `2.373` | `55,880` | Non-competing alone fails cancellation |
| `transformer` *(RoPE softmax, `≥ 0`)* | `54.34% ± 4.00%` | `1.967` | `67,008` | Nonnegative spotlight struggles to extrapolate |
| **`real-signed-cos`** *(real `w ∈ [-1, +1]`)* | **`63.54% ± 5.20%`** | **`1.221`** | `67,040` | Signed cancellation explains ~70% of jump (`+9.2%` acc, `-0.746` loss) |
| **`track-a-phase`** *(full 2D `⟨q, k*⟩` + `v · e^{iΔφ}`)* | **`67.53% ± 3.02%`** | **`1.195`** | `66,880` | **Extra `+3.99%` acc, lower loss, ~42% lower seed std over `real-signed-cos`** |

**Verdict (Track A `PhaseTransportAttention`):** **FIRST CLEAR PASS.** Unlike v1 (where dropping `Im(⟨q, k*⟩)` hid any advantage), keeping the full complex phase-transport phasor beat **every** real control — including the strict `real-signed-cos` twin — at exact parameter parity and zero MLP.

### 2. Track A — Non-Abelian Group Composition (`group_s3`, `L=32`, `steps=200`, `mlp=1x`, `runs/v2_group_s3.json`)
All 5 models stayed barely above chance (`16.7%`, `ln(6)=1.792`): `real-mix+softmax` `24.03% ± 0.42%` (`1.646`), `track-a-hrr` `23.26%` (`1.681`), `track-a-ghrr` `22.92%` (`1.673`), `track-a-phase` `22.62%` (`1.670`), `transformer` `22.37%` (`1.707`). Too short / `GHRR`'s additive `b_t` + damped wrapper hasn't separated yet — needs longer steps and a pure multiplicative `M_t = U_t @ M_{t-1}` test.

### 3. Track B — Iterative Settling (`graph2color`, `K_train=4 → K_eval=4, 8, 16, 32`)
- **Flat edge-list tokens (`runs/v2_trackb_graph2color.json`, `N=8`):** Task-design trap — both `looped-transformer` and `track-b-kuramoto` hit exact `57.14% ± 0.00%` (`4/7` nodes, just flipping pinned node `0`'s color) and decayed toward `50%` at `K=16, 32`.
- **Adjacency-masked coupling (`runs/v2_trackb_graph2color_adj.json`, `N_train=8, K_train=4 → N_eval=16` 15-hop path):**

| Model | `K=4` | `K=8` | **`K=16`** | **`K=32`** | Params |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`looped-transformer`** *(real control)* | `63.30% ± 0.19%` (`0.512`) | `76.64% ± 0.19%` (`0.327`) | **`100.00% ± 0.00%` (`0.003`)** | **`100.00% ± 0.00%` (`0.004`)** | `49,856` |
| `track-b-kuramoto` *(sphere oscillators)* | `63.08% ± 0.15%` (`0.515`) | `75.76% ± 0.37%` (`1.223`) | `79.06% ± 0.18%` (`1.352`) | `79.06% ± 0.18%` (`1.401`) | `45,889` |

**Verdict (Track B `KuramotoWaveBlock`):** **FAILED current falsification bar** — while both learned multi-hop propagation past `K_train=4`, `looped-transformer` achieved **flawless `100.00%` at `K=16, 32`** (`loss 0.003`) while `track-b-kuramoto` stalled at `79.06%` with diverging eval loss (`0.515 → 1.401`) because continuous natural-frequency rotation (`ω z`) lacks a stable fixed point on solved nodes.

### Next Moves
1. **Push `PhaseTransportAttention` further** (our winning discovery!): test `contradict` sample-efficiency curve (`N = 64, 128, 256, 512`), `L_eval = 256/512`, `role_bind`, and hybrid `real-signed-cos` / `phase-transport` + `real-mix` layers.
2. **Test pure multiplicative `GHRR U(2)`** (`M_t = U_t @ M_{t-1}`, no additive dilution) on `group_s3` and `role_bind`.
3. **Fix or retire `KuramotoWaveBlock`:** test removing/gating `ω` (fixed-point phase settling) vs. accepting that a **looped real Transformer** already dominates constraint-graph propagation — and if so, try combining **`looped` + `PhaseTransportAttention`** (a *looped phase-interference* reasoner — synthesis beyond both source papers!).

---

## Independent Audit (Gemini Hydrogen XHigh) & Round 2 Confirmatory Results

- **Date:** 2026-12-25
- **Code:** `exp_round1.py`, `exp_round2.py` | **Data:** `runs/v2_exp_b_s3.json`, `runs/v2_exp_c_trackb.json`, `runs/v2_r2_p1_s3.json`, `runs/v2_r2_p2_contradict.json`, `runs/v2_r2_p3_trackb.json`.
- **Critical Stage 1 issues caught by the Hydrogen XHigh audit (all fixed in Round 2):**
  1. `make_role_bind_batch` had a `100.0%` `last-dst` shortcut (fixed in `make_role_bind_clean_batch` → `55.5%`).
  2. `make_contradict_batch` had `19.7%` ties (class `0` skewed to `31.7%`) and a `43.2%` last-3-token leak (fixed in `make_contradict_clean_batch`: **`0` ties**, uniform classes `[0.235, 0.252, 0.261, 0.252]`, full uniform shuffle).
  3. **`1/sqrt(L)` and `1/sqrt(deg)` scaling** caused `O(√L)` variance blowup on extrapolation (fixed to `1/L` and `1/deg`).
  4. **`cayley_u2` cannot hit eigenvalue `-1` at finite weights** (required by every `S_3` transposition) — fixed with surjective closed-form **`expm_u2`** (`unitarity_err ≤ 2.38e-07`, exact `-1` at finite params).
  5. **Confound fixes:** `transformer-nope` control added, `nn.Embedding + RMSNorm` parity matched (`~67k` active params), dead `pos_emb` (`16,384` params) removed, `sign_c` discontinuity tested via `signed-smooth`, and `FairKuramotoEnergyLM` fixed (`ω=0`, `1/deg`, symmetric `q == k`, `inj`, in-loop MLP, bounded `η ≤ 0.25`).

### Priority 1 (H2): Non-Abelian `S_3` Group — Exact `294` Params (`L_train=16 → L_eval=16, 64, 256`, 5 seeds, `runs/v2_r2_p1_s3.json`)

| Model | `L=16` | `L=64` *(4×)* | `L=256` *(16×)* | Peak Seed (`L=16 / L=64 / L=256`) |
| :--- | :---: | :---: | :---: | :---: |
| `pure-u1-comm` *(commutative)* | `41.40% ± 5.04%` (`1.186`) | `26.77% ± 7.54%` (`1.697`) | `21.18% ± 7.37%` (`2.040`) | `45.0% / 36.0% / 34.0%` |
| `pure-u2-cayley` *(singular at `-1`)* | `70.63% ± 31.45%` (`0.797`) | `38.58% ± 15.62%` (`1.763`) | `22.02% ± 3.85%` (`2.334`) | `95.1% / 54.1% / 26.1%` |
| **`pure-u2-expm`** *(surjective `U(2)`)* | **`76.85% ± 25.04%`** (**`0.501`**) | **`60.91% ± 33.47%`** (**`1.087`**) | **`29.24% ± 15.32%`** (`2.639`) | **`100.0% / 96.4% / 54.1%`** |

**Verdict (H2): CONFIRMED.** Surjective `expm_u2` broke past the Cayley `-1` singularity and hit **`100.00%` on `2/5` seeds at `L=16` (`loss 0.019`)** and **`96.4%` at `L=64`** with only **`294` parameters** (vs. `pure-u1-comm`'s abelian ceiling `45.0%`).

### Priority 2 (H1): Clean `contradict` (`0` ties, `0` leak, `1/L`, exact `nn.Emb + RMSNorm`, `mlp=0x`, 5 seeds × `1024` eval queries/seed, `runs/v2_r2_p2_contradict.json`)

**Streaming (`steps=300`):**

| Model | `L=33` *(in-dist)* | `L=129` *(4×)* | `L=257` *(8×)* | Params |
| :--- | :---: | :---: | :---: | :---: |
| `softmax-rope` | `99.8% ± 0.1%` (`0.023`) | `77.9% ± 6.8%` (`0.597`) | `64.5% ± 6.0%` (`0.973`) | `67,008` |
| `phase-sqrtL` *(buggy `1/√L`)* | `100.0% ± 0.0%` (`0.009`) | `86.4% ± 3.5%` (`0.477`) | `69.4% ± 5.1%` (`1.378`) | `67,040` |
| `softmax-nope` | `99.8% ± 0.2%` (`0.020`) | `94.0% ± 2.6%` (`0.158`) | `88.2% ± 3.8%` (`0.310`) | `67,008` |
| `signed-smooth` | **`100.0% ± 0.0%`** (**`0.007`**) | `96.3% ± 1.8%` (`0.125`) | `87.8% ± 4.4%` (`0.310`) | `67,040` |
| **`signed-1L`** | **`100.0% ± 0.0%`** (`0.020`) | `96.6% ± 1.4%` (`0.140`) | **`91.7% ± 2.5%`** (**`0.269`**) | `67,040` |
| **`phase-1L`** | **`100.0% ± 0.0%`** (`0.008`) | **`96.7% ± 2.1%`** (**`0.120`**) | `89.3% ± 3.6%` (`0.288`) | `67,040` |

**Low-Data (`n_train=256`, `steps=250`):**

| Model | `L=33` *(in-dist)* | `L=129` *(4×)* | `L=257` *(8×)* | Params |
| :--- | :---: | :---: | :---: | :---: |
| `softmax-rope` | `83.3% ± 2.4%` (`0.513`) | `64.9% ± 1.7%` (`1.168`) | `56.6% ± 4.8%` (`1.519`) | `67,008` |
| `phase-sqrtL` *(buggy `1/√L`)* | `95.2% ± 1.3%` (`0.142`) | `78.3% ± 3.4%` (`0.827`) | `63.7% ± 4.7%` (`1.638`) | `67,040` |
| `softmax-nope` | `95.0% ± 2.5%` (`0.149`) | `85.7% ± 4.1%` (`0.393`) | **`78.2% ± 3.5%`** (`0.639`) | `67,008` |
| `signed-1L` | `98.0% ± 0.6%` (`0.076`) | `83.9% ± 2.3%` (`0.400`) | `72.5% ± 3.4%` (`0.703`) | `67,040` |
| `signed-smooth` | **`98.2% ± 0.5%`** (**`0.060`**) | `85.8% ± 3.7%` (`0.367`) | `77.2% ± 4.4%` (`0.605`) | `67,040` |
| **`phase-1L`** | `97.9% ± 0.8%` (`0.066`) | **`86.5% ± 2.2%`** (**`0.329`**) | `77.1% ± 4.4%` (**`0.600`**) | `67,040` |

**Verdict (H1): REVISED & HONEST.**
- Fixing **`1/√L → 1/L`** (`+19.9%` at `L=257`) and **removing RoPE** (`+23.7%` at `L=257`) accounted for the dramatic Stage 1 gains.
- **Signed/phase `1/L` attention beats `softmax-nope` cleanly** at `L=33` low-data (`98%` vs `95%`), `L=129` (`96.7%` vs `94.0%`), and `L=257` streaming (`91.7%` vs `88.2%`).
- **Between `phase-1L` and `signed-1L`/`signed-smooth`:** **essentially a draw** (`phase-1L` has slightly lower loss at `L=129`/`257`, `signed-1L` leads streaming `L=257` acc `91.7%` vs `89.3%`). Do **not** claim 2D complex phase transport decisively beats real signed `1/L` attention on cancellation.

### Priority 3 (H3/H4): Clean Track B `graph2color_adj` (`1/deg`, `0` dead params, 5 seeds, `runs/v2_r2_p3_trackb.json`)

| Model | Active Params | `N=16, K=16` | `N=16, e=2, K=32` | **`N=32, K=32`** | **`N=32, K=64`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`looped-softmax`** | `33,472` | **`100.0%` (`0.002`)** | **`100.0%` (`0.003`)** | **`100.0%` (`0.002`)** | **`100.0%` (`0.003`)** |
| **`kuramoto-energy-1deg`** | `29,377` | **`99.5%` (`0.036`)** | **`100.0%` (`0.001`)** | `73.8%` (`2.343`) | `73.2%` (`2.401`) |
| `looped-phase-realemb` | `33,480` | `90.4%` (`0.637`) | `98.5%` (`0.083`) | `69.7%` (`2.015`) | `69.6%` (`1.819`) |
| `looped-signed-1deg` | `33,480` | `87.7%` (`0.266`) | `88.9%` (`0.377`) | `66.4%` (`1.949`) | `68.1%` (`1.773`) |
| `looped-phase-cemb` | `33,384` | `86.5%` (`0.714`) | `89.0%` (`0.838`) | `66.0%` (`2.292`) | `68.3%` (`2.076`) |
| `looped-signed-smooth` | `33,480` | `87.5%` (`0.728`) | `80.0%` (`1.303`) | `63.3%` (`2.395`) | `63.3%` (`2.464`) |

**Verdict (H3/H4):** Fixing the 4 audit bugs revived `kuramoto-energy-1deg` from `79.1%` → **`99.5–100.0%` at `N=16`**, and proved `nn.Embedding + RMSNorm` beats `ComplexEmbedding + ComplexRMSNorm` (`98.5%` vs `89.0%`). However, **`looped-softmax` uniquely extrapolated to `100.0% (0.002)` at `N=32, K=64`**. Keep `looped-softmax` as the iterative constraint-solving backbone.

See [`NEXT_ARCHITECTURE_PLAN.md`](NEXT_ARCHITECTURE_PLAN.md) for the distilled **Wave-LM v3** architecture keeping only the mechanisms that survived adversarial testing.

---

## Wave-LM v3 — Tri-Algebraic Hybrid & Diff Transformer Comparison (CPU)

- **Date:** 2026-12-25
- **Code:** `wave_v3.py`, `bench_v3.py` | **Data:** `runs/v3_exp1_diff_vs_signed.json`, `runs/v3_exp2_role_bind.json`, `runs/v3_exp3_multiskill.json`.
- **Unit test & parity gate (all PASSED):**
  - Strict causality across all 9 v3 models: `0.00e+00` leak.
  - `SU(2)` unit quaternion `quat_exp`: `norm_err=1.19e-07`, exact eigenvalue `-1` (`8.74e-08`), `noncomm=1.530`; `quat_assoc_scan` vs. sequential Hamilton loop: `4.77e-07`.
  - `TriAlgebraicScan` (`22` scalar / `22` `U(1)` / `20` `SU(2)`): **`12,672 == RealMixedScan(12,672)` exact parameter parity!**
  - `DiffTransformerAttention` (`arXiv:2410.05258`, 1-indexed `λ_init=0.356`): `subtraction_err=0.00e+00`.

### Exp 1 — `contradict_clean`: Diff Transformer vs. `signed-1L` vs. `dual-attn` (`mlp=0x`, 5 seeds × `1024` eval queries/seed, `runs/v3_exp1_diff_vs_signed.json`)

**Streaming (`steps=300`):**

| Model *(~67k params)* | `L=33` *(in-dist)* | `L=129` *(4×)* | `L=257` *(8×)* | Time |
| :--- | :---: | :---: | :---: | :---: |
| `diff-transformer` *(2 softmax maps)* | `99.9% ± 0.1%` (`0.014`) | `92.6% ± 2.3%` (`0.191`) | `84.6% ± 4.7%` (`0.395`) | `220.8s` |
| `transformer-nope` | `99.8% ± 0.2%` (`0.020`) | `94.0% ± 2.6%` (`0.158`) | `88.2% ± 3.9%` (`0.309`) | `89.3s` |
| `signed-1L` | `100.0% ± 0.0%` (`0.019`) | `95.3% ± 2.9%` (`0.153`) | `87.7% ± 4.5%` (`0.319`) | `242.9s` |
| `signed-smooth` | **`100.0% ± 0.0%`** (**`0.007`**) | **`96.3% ± 1.8%`** (`0.125`) | `87.8% ± 4.4%` (`0.310`) | `227.7s` |
| **`dual-attn`** *(50% softmax + 50% signed-smooth)* | **`100.0% ± 0.0%`** (**`0.007`**) | `96.1% ± 1.5%` (**`0.108`**) | **`89.3% ± 2.3%`** (**`0.268`**) | **`160.5s`** |

**Low-Data (`n_train=256`, `steps=250`):**

| Model *(~67k params)* | `L=33` *(in-dist)* | `L=129` *(4×)* | `L=257` *(8×)* | Time |
| :--- | :---: | :---: | :---: | :---: |
| `diff-transformer` | `94.2% ± 1.6%` (`0.167`) | `84.8% ± 3.2%` (`0.494`) | `77.9% ± 4.2%` (`0.775`) | `192.4s` |
| `transformer-nope` | `95.0% ± 2.5%` (`0.149`) | `85.7% ± 4.1%` (`0.393`) | **`78.3% ± 3.5%`** (`0.639`) | `56.1s` |
| `signed-1L` | `98.0% ± 0.9%` (`0.076`) | `85.8% ± 1.6%` (**`0.361`**) | `76.6% ± 2.3%` (`0.614`) | `207.4s` |
| **`signed-smooth`** | **`98.2% ± 0.5%`** (**`0.060`**) | `85.8% ± 3.7%` (`0.367`) | `77.2% ± 4.4%` (**`0.605`**) | `194.4s` |
| **`dual-attn`** | `96.3% ± 1.3%` (`0.102`) | **`87.1% ± 1.7%`** (`0.396`) | `78.2% ± 3.0%` (`0.682`) | **`127.0s`** |

### Exp 2 — `role_bind_clean` (Shortcut Broken `100% → 55.5%`, chance `16.7%`, 3 seeds, `mlp=4x`, `runs/v3_exp2_role_bind.json`)

| Model | `L=52` *(in-dist)* | `L=100` *(2×)* | Params |
| :--- | :---: | :---: | :---: |
| `transformer-nope` | `19.1% ± 2.1%` (`1.788`) | `18.8% ± 0.4%` (`1.791`) | `199,872` |
| `diff-transformer` | `19.9% ± 1.4%` (`1.784`) | `17.9% ± 1.0%` (`1.789`) | `200,064` |
| `wave-v3-u` *(unitary `SU(2)`, no decay)* | `31.2% ± 2.4%` (`1.695`) | `30.2% ± 1.0%` (`1.710`) | `188,740` |
| `mix2+softmax` *(2-way)* | `37.6% ± 1.6%` (`1.573`) | `37.8% ± 2.8%` (`1.571`) | `188,736` |
| **`tri+softmax`** *(3-way damped `SU(2)`)* | **`38.0% ± 3.1%`** (**`1.541`**) | `37.9% ± 2.2%` (**`1.555`**) | `188,736` |
| **`wave-v3`** *(3-way + `dual-attn`)* | `37.1% ± 3.3%` (`1.571`) | **`38.1% ± 2.5%`** (`1.568`) | `188,740` |

### Exp 3 — Combined Multi-Skill Suite (`steps=250`, `mlp=4x`, 3 seeds `42, 123, 456`, `runs/v3_exp3_multiskill.json`)

| Arm *(~188–207k params)* | `parity` *(50%)* | `mod3` *(33.3%)* | `group_s3` *(16.7%)* | `brackets` *(12.5%)* | `mqar` *(3.1%)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `transformer-nope` | `52.2%` (`0.677`) | `35.4%` (`1.082`) | `22.3%` (`1.699`) | `74.3%` (`0.670`) | `17.7%` (`2.441`) |
| `diff-transformer` | `52.0%` (`0.677`) | `35.4%` (`1.079`) | `22.8%` (`1.694`) | `73.2%` (`0.693`) | **`20.3%`** (**`2.253`**) |
| `mix2+softmax` *(2-way)* | `84.7%` (`0.343`) | **`52.9%`** (**`0.855`**) | `24.7%` (`1.629`) | `90.2%` (`0.285`) | `7.0%` (`3.337`) |
| **`tri+softmax`** *(3-way)* | **`90.5%`** (**`0.197`**) | `49.2%` (`0.885`) | **`24.8%`** (`1.631`) | `91.5%` (`0.253`) | `6.5%` (`3.355`) |
| **`wave-v3`** *(3-way + dual)* | `85.0%` (`0.285`) | `40.1%` (`1.002`) | `24.3%` (`1.642`) | **`93.0% ± 0.9%`** (**`0.223`**) | `3.2%` (`3.469`) |

### Honest Wave-LM v3 Takeaways
1. **`dual-attn` (50% fused `softmax-nope` + 50% `signed-smooth 1/L`) beat Microsoft's 2-map `diff-transformer` across every `contradict_clean` condition** — lowest streaming loss at all 3 lengths (`0.007 / 0.108 / 0.268`), highest streaming `L=257` acc (`89.3% ± 2.3%` vs. `84.6% ± 4.7%`), highest low-data `L=129` acc (`87.1%` vs. `84.8%`), and `~27–34%` faster.
2. **`tri+softmax` (3-way `scalar + U(1) + SU(2)` quaternion scan + full `softmax` attention, `11k` fewer params than Transformers) is the best all-around `3:1` hybrid** — beating `mix2+softmax` on `parity` (`90.5%` vs. `84.7%`), `brackets` (`91.5%` vs. `90.2%`), `role_bind_clean` (`38.0%` / `1.541` vs. `37.6%` / `1.573`), and `group_s3` (`24.8%`), while crushing both pure-attention Transformers on state tracking.
3. **Damped `SU(2)` beats pure unitary `SU(2)` on selective tracking** (`role_bind_clean`: `wave-v3` `38.1%` vs. `wave-v3-u` `30.2%`). Note all recurrence arms plateaued near `~38%` at 350 steps — still far from solved, though double both Transformers (`~18–19%`).
4. **Attention-budget trade-off:** in a **`3:1` hybrid** (only 1 attention layer = 4 heads), spending 2 heads on `signed-smooth` (`wave-v3`) lifted `brackets` to `93.0% ± 0.9%` (`0.223`) but starved exact lookup (`mqar`: `3.2%` vs. `6.5–7.0%`). Meanwhile `diff-transformer` shone on `mqar` (`20.3%`, 4 attention layers = 16 heads!).
5. **Clean next architecture move:** test a **`1:1` or `2:1` `tri + dual-attn`** layout (more lookup capacity for `mqar` while keeping `signed-smooth` cancellation + `SU(2)` state tracking!) on **Colab GPU** with longer steps (`1000–1500`) and real language reasoning (bAbI / ProofWriter-style).
