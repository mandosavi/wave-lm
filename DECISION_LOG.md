# Decision & Rejection Log — `wave-lm`

Open research is only useful if **dead ends, bugs, and rejected ideas are as visible as wins**. Every architectural change in this repository is logged here with **what we tried → what happened → decision → why**.

For raw metrics and per-seed tables, see [`RESULTS.md`](RESULTS.md) and [`runs/`](runs).

---

## 1. Rejected Ideas & Why We Dropped Them

| # | What We Tried | What Actually Happened | Decision & Why |
| :---: | :--- | :--- | :--- |
| **R1** | **Pure global-wave LM** (no attention at all: `wave-fft` / `wave-scan` only) | Bounded by theory (*Jelassi et al.*, *Zoology*) on verbatim copying & associative recall (`mqar`). | **Rejected.** Always keep attention layers in the stack for exact discrete lookup. |
| **R2** | **End-to-end complex residual stream** (`ComplexEmbedding + ComplexRMSNorm` across every layer) | In Run 1, the `parity` jump (`56% → 88%`) turned out to come from **removing softmax**, not complex numbers (`cplx+pct` `87.9%` vs. real control `real-rot+sigmoid` `86.8%`). In Run 2 (`3` seeds), real mixed hybrids beat `cplx-mix+pct` on `parity` (`92.9%` vs `90.7%`), `mod3` (`53.2%` vs `44.6%`), and `brackets` (`93.2%` vs `90.7%`). In v2 Round 2, `ComplexEmbedding + ComplexRMSNorm` actively *hurt* vs. `nn.Embedding + RMSNorm` (`looped-phase-cemb 89.0%` vs `realemb 98.5%`; `signed-cemb 74.3%` vs `realemb 81.2%`). | **Rejected.** Kept a plain real residual stream (`nn.Embedding + RMSNorm`). It's faster, Tensor-Core-friendly, and more accurate — the algebraic *actions* inside the mixers matter, not wrapping the front door in `(re, im)`. |
| **R3** | **Complex Hermitian softmax (`cplx+csoftmax`)** | Scored `59.51%` on `parity` in Run 1 vs. `87.87%` for `cplx+pct` and `61.78%` for `real-rot+softmax` on `mod3`. | **Rejected (omitted from Run 2+).** Row-wise softmax over complex dot products broke the phase-retention benefit without beating real softmax hybrids. |
| **R4** | **Pure single-type recurrence** (`scalar`-only or `rot`-only) | In Run 2 (`3` seeds, cosine LR), pure `scalar` struggled on `parity` (`57.6%`), while pure `rot` dropped on `brackets` (`82–84%`) and `mqar` (`3.0–3.2%`). | **Rejected as standalone.** Replaced by mixed-channel recurrence (Decision **K1**), which swept **12-for-12**. |
| **R5** | **Cayley transform for `U(2)` (`cayley_u2`)** | Hit `~85%` ceiling on `S_3` at `L=16` and collapsed to `38.6%` (`L=64`) / `22.0%` (`L=256`). Audit proved every `S_3` transposition has eigenvalue **`-1`**, which in `U = (I - S)⁻¹(I + S)` lies strictly at `‖S‖ → ∞`! | **Rejected.** Replaced by surjective closed-form `expm_u2` / unit-quaternion `quat_exp` (Decision **K2**), which hits `-1` cleanly at finite weights (`‖v‖ = π/2`). |
| **R6** | **`1/sqrt(L)` and `1/sqrt(deg)` attention scaling** | Looked fine at `L_train=33`, then **blew up** at `L=129, 257` (`loss 0.56 → 2.95`!) and caused degree-dependent gain on `graph2color` (`N=8 → 16`). Any non-zero mean residual grows as `O(√L)`. | **Rejected.** Switched strictly to mean-normalized **`1/L`** and **`1/deg`**, jumping `contradict_clean` `L=257` from `69.4% → 89.3%` (`loss 1.378 → 0.288`)! |
| **R7** | **Perpetual-spin Kuramoto oscillators (`KuramotoWaveBlock` with `ω`, AKOrN-style)** | On `graph2color_adj` (`N_train=8, K_train=4 → N_eval=16, 32`), stalled at `79.1%` (`loss 1.401`) while `looped-softmax` hit `100.0%` (`loss 0.002`). Even after fixing all 4 audit bugs (`FairKuramotoEnergyLM`: `ω=0`, `1/deg`, symmetric `q == k`, `inj` + in-loop MLP), it reached **`99.5–100.0%` at `N=16`** but dropped to **`73.2%` at `N=32, K=64`** vs. **`100.0%` for `looped-softmax`**. | **Rejected for long-depth propagation.** Unconstrained `ω z` has no stable fixed point on solved nodes, and even conservative energy-based coupling lagged `looped-softmax` at `4×` graph size (`16×` depth). |
| **R8** | **Claiming 2D complex `PhaseTransportAttention` beats real `signed-1L` on cancellation** | Stage 1 initially showed `track-a-phase` (`67.5%`) beating `real-signed-cos` (`63.5%`) and `transformer` (`54.3%`). After fixing **all 3 confounds** (RoPE vs NoPE, `ComplexEmbedding` vs `nn.Embedding`, `1/√L` vs `1/L`) and the task bugs, **`signed-1L`/`signed-smooth` and `phase-1L` essentially tied** (`L=257` streaming: `91.7%` vs `89.3%`; `L=129` low-data: `85.8%` vs `86.5%`, `loss 0.367` vs `0.329`). | **Claim rejected / simplified to real `signed-smooth 1/L`.** Keeping our own honesty bar prevented overclaiming complex attention when real signed `[-1, +1] / L` achieved virtually the same win with simpler, faster math. |
| **R9** | **Pure unitary (undamped) `SU(2)` in `wave-v3-u` for object tracking** | On `role_bind_clean`, `wave-v3-u` (`r_q = 1`, no decay) scored **`30.2%` (`1.710`)** at `L=100` vs. **`38.1%` (`1.568`)** for damped `wave-v3` (`r_q ∈ (0, 1)`). | **Rejected for stateful tracking.** Real transfer tasks need selective *forgetting* when an item moves to a new owner — not eternal accumulation. (Unitary `SU(2)` remains right for pure closed group products like `S_3`.) |
| **R10** | **Born-rule-only readout (`\|ψ\|²`)** | Squaring amplitudes destroys sign/phase polarity right before the vocab head. | **Rejected as default.** Always keep linear real projection (sign-preserving). |
| **R11** | **50/50 dual-head split inside a `3:1` hybrid (`wave-v3` = only 2 softmax heads total)** | Lifted `brackets` to **`93.0% ± 0.9%` (`0.223`)**, but starved exact lookup on `mqar` (`3.2%` vs `6.5–7.0%` for `tri+softmax` and `17.7–20.3%` for 4-layer Transformers) and dipped `mod3` (`40.1%` vs `49.2%`). | **Not rejected globally — layout mismatch.** `dual-attn` shines when attention has enough capacity (`contradict_clean`: beat Diff Transformer at every length!). In a `3:1` hybrid, only 1 layer is attention, so cutting it to 2 softmax heads over-starves recall. Next GPU test tries **`1:1` and `2:1` layouts** (plus `3 softmax + 1 signed` head). |

---

## 2. Bugs & Task Shortcuts Caught (Why Auditing Matters)

Every one of these was caught during our independent **Gemini Hydrogen (XHigh)** audit (or during our own follow-up checks) and fixed before drawing final conclusions:

1. **Zero-padded FFT dtype bug (v1):** `torch.fft` required explicit `torch.complex(kr.float(), ki.float())` to keep causality leak at `4.77e-07` float rounding.
2. **Unscheduled constant LR (Run 1 → Run 2):** Constant `lr=2e-3` caused severe late-training spikes (`0.7629` on `parity`, `1.4602` on `mod3`) and made single-seed rankings noisy (`real-rot+softmax` looked like `61.8%` on `mod3` in Run 1, reverted to `40.8% ± 3.7%` across 3 seeds). **Fix:** linear warmup (`10%`) + cosine decay + deterministic per-seed data streams + exact token-weighted `eval_loss`.
3. **`make_role_bind_batch` 100.0% shortcut (v2 Stage 1):** Both valid (`60%`) and distractor (`40%`) branches left `dst == holder[r]`, so reading the last `dst` solved `1024/1024 = 100.0%` with zero tracking! **Fix:** `make_role_bind_clean_batch` sets both `src != h` and `dst != h` on invalid triples (naive shortcut dropped **`100.0% → 55.5%`**).
4. **`make_contradict_batch` ties & last-3 leak (v2 Stage 1):** Had `19.7%` ties (skewing class `0` to `31.7%` via `argmax`) and injected `+winner` at the end (`43.2%` last-3 leak at `L=33`). **Fix:** `make_contradict_clean_batch` enforces strict unique winner (`0` ties), uniform class frequencies (`~25%` each), and uniformly shuffles all body tokens.
5. **Flat edge-list shortcut in `graph2color` (v2 Stage 1):** On any 8-node bipartite path, `4/7 = 57.14%` of unpinned nodes have the opposite color from pinned node `0`. Both models memorized that constant prior instead of parsing edge tuples. **Fix:** pass explicit `(B, N, N)` adjacency mask directly as the coupling graph (matching real AKOrN).
6. **RoPE vs. NoPE confound (v2 Round 1):** Comparing NoPE wave attention against RoPE Transformers unfairly hurt Transformers on order-free `contradict` length extrapolation (`L=257`: `45.6%` RoPE vs `59.8%` NoPE → later `64.5%` vs `88.2%`). **Fix:** all subsequent baselines use **`transformer-nope`** (`NoPE` fused-SDPA softmax).
7. **Dead `pos_emb` & `omega_raw` params (v2 Stage 1):** `16,384` unused `pos_emb` params inflated `LoopedRealTransformer`'s reported count (`49,856` vs `33,472` active). **Fix:** removed unused `pos_emb` in `CleanLoopedLM` / `FairKuramotoEnergyLM`.
8. **1-indexed `λ_init` in `DiffTransformerAttention` (v3):** Corrected layer index from `0..L-1` to `1..L` (`λ_init(1) = 0.356`) to match Ye et al. (`arXiv:2410.05258`) faithfully.
9. **`RealSignedCosineAttention` discontinuity at `c = 0`:** `c / sqrt(c² + 1e-6)` creates a sharp sign jump; added `signed-smooth` (`tanh(scale * c)`) as a smooth control (which turned out to beat `signed-1L` on low-data `contradict_clean` `L=33, 257` and streaming `L=129`!).

---

## 3. Kept Decisions & Exact Rationale

| # | Kept Decision | Evidence | Why It Stayed |
| :---: | :--- | :--- | :--- |
| **K1** | **50/50 Mixed-Channel Recurrence** (`scalar + rot`) | **12-for-12 sweep** across 3 families × 4 tasks in Run 2 (exact param parity; `brackets` std cut `5.05% → 1.06%`). | Separating monotonic memory/counters from cyclic rotations stops them fighting over the same channels. |
| **K2** | **Surjective `SU(2)` Unit Quaternions (`quat_exp` / `expm_u2`)** | `294` params hit **`100.0%` (`0.019`)** on `S_3` at `L=16` and **`96.4%`** at `L=64` vs. `U(1)`'s `45.0%` ceiling. | Only 4 real floats + Hamilton product (~2× fewer FLOPs than `2×2` complex matrices), exact norm `= 1`, reaches eigenvalue `-1` cleanly, `O(log L)` associative scan. |
| **K3** | **Wave-LM v3 `TriAlgebraicScan`** (`scalar + U(1) + SU(2)` = `22/22/20` at `d=64`) | Exact parameter parity (`12,672 == RealMixedScan`). As `tri+softmax`, beat `mix2+softmax` on `parity` (`90.5%` vs `84.7%`), `brackets` (`91.5%` vs `90.2%`), `role_bind_clean` (`38.0% / 1.541`), and `group_s3` (`24.8%`) — with **`11k` fewer params than Transformers**. | Clean 3-part inductive bias: **fade** (memory) + **2D spin** (cycles) + **3D twist** (order). |
| **K4** | **`DualHeadAttention`** (50% fused `softmax-nope` + 50% `signed-smooth 1/L`) | Beat Microsoft's 2-map `diff-transformer` across **every** `contradict_clean` length (stream `L=257`: `89.3% / 0.268` vs `84.6% / 0.395`; low-data `L=129`: `87.1%` vs `84.8%`) and ran **`~27–34%` faster**. | Mirrors K1's principle inside attention: dedicated lookup heads (`softmax`) + dedicated cancellation heads (`signed-smooth 1/L`). |
| **K5** | **Weight-tied `looped-softmax` with stimulus injection** | **`100.00%` (`0.002–0.003`)** on `N=8, K=4 → N=32, K=64` (`4×` graph size, `16×` depth). | Reliable test-time compute backbone for multi-hop constraint propagation — strictly beat Kuramoto and looped non-softmax variants at `N=32`. |
| **K6** | **Real residual stream (`nn.Embedding + RMSNorm`)** | Beat/tied complex wrappers everywhere with zero complex matmul overhead. | Keeps the architecture clean, hardware-friendly, and free of unneeded complexity. |
| **K7** | **Public honesty standard & frozen baselines** | `wave_lm.py`/`benchmarks.py` and `wave_v2.py`/`tasks_v2.py`/`bench_v2.py` stay frozen; raw JSONs in `runs/`. | Every new claim must beat fair, reproducible baselines — including `NoPE`, `signed-smooth`, `looped-softmax`, and `diff-transformer`. |

---

## 4. Open Questions Still Waiting on GPU Proof

1. **Attention-budget fix (`1:1` / `2:1` `tri + dual-attn` & `3 softmax + 1 signed` head):** does restoring softmax lookup capacity close the `mqar` gap (`6.5%` vs `17.7–20.3%` at 250 steps) while keeping `parity`/`mod3`/`brackets`/`contradict` wins?
2. **Longer `role_bind_clean` & `group_s3` training (`1500+` steps):** our `3:1` hybrids doubled chance on `role_bind_clean` (`~38%` vs `~19%`) and edged `group_s3` (`24.8%` vs `22.3%`), but neither task is converged yet on CPU.
3. **Combined single-model training:** can *one* `wave-v3` checkpoint learn all 7 skills jointly?
4. **Real language reasoning transfer:** bAbI-style multi-hop entity/object QA, ProofWriter-style deduction with negation/contradictions, and nested code-scope tracking.
5. **Fused GPU kernels vs. fused SDPA:** pure-PyTorch `quat_assoc_scan` isn't optimized on CPU/GPU yet; real wall-clock speedups need a fused Triton/CUDA scan.
