# Wave-LM v3 — Distilled Next Architecture Plan

After Run 1, Run 2 (CPU multi-seed), Stage 1 v2, an **independent Hydrogen (XHigh) audit**, and Round 2 confirmatory experiments (fixing every bug and confound), we now know **exactly which wave/quantum mechanisms actually earned their place** — and which ones to retire.

---

## 1. Keep vs. Retire Scorecard

### Verified KEEP (Survived Brutal Adversarial Controls)
| Mechanism | Evidence | Why It Actually Works |
| :--- | :--- | :--- |
| **50/50 Mixed-Channel Recurrence** (`scalar` + `rot`) | **12-for-12 sweep** across 3 families × 4 tasks in Run 2 (`parity` `92.9%`, `mod3` `53.2%`, `brackets` `93.2%` with std `5.05% → 1.06%`) | Stops monotonic counting/memory channels from fighting cyclic rotational channels |
| **Surjective Non-Commutative `U(2)` / `SU(2)` Evolution (`expm_u2`)** | **`294` params** hit **`100.0%` (`loss 0.019`)** on `S_3` at `L=16` and **`96.4%` at `L=64`** (`4×` extrap) vs. `U(1)` ceiling `45.0%` | Non-commutativity (`AB ≠ BA`) + exact `-1` eigenvalue reachability breaks the diagonal SSM barrier |
| **Signed `1/L`-Normalized Attention (`signed-1L` / `signed-smooth`)** | On clean `contradict` (`0` ties, `0` leak, `mlp=0x`): beat `softmax-nope` at `L=33` low-data (`98.2%` vs `95.0%`), `L=129` (`96.6%` vs `94.0%`), and `L=257` streaming (`91.7%` vs `88.2%`). **`1/L` beat `1/√L` by `+19.9%`!** | Allows native negative subtraction (`-1`) without `O(√L)` variance blowup |
| **Weight-Tied `Looped-Softmax` with Stimulus Injection** | **`100.00%` (`loss 0.002–0.003`)** on `N=8, K=4 → N=32, K=64` bipartite constraint propagation (`4×` graph size, `16×` depth) | Stable fixed-point message passing with sharp normalization |

### RETIRE (Did Not Earn Complexity vs. Fair Controls)
- **End-to-end `ComplexEmbedding + ComplexRMSNorm` residual stream** — tied or *lost* to `nn.Embedding + RMSNorm` across v1 and v2 (`looped-phase-cemb 89.0%` vs `realemb 98.5%`; `signed-cemb 74.3%` vs `realemb 81.2%`).
- **`cayley_u2`** — strictly dominated by surjective `expm_u2` (eigenvalue `-1` stuck at `‖params‖ → ∞`).
- **`1/sqrt(L)` and `1/sqrt(deg)` scaling** — causes catastrophic length/degree variance drift.
- **Unconstrained `KuramotoWaveBlock` with perpetual `ω`** — even after fixing all 4 bugs (`kuramoto-energy-1deg` hit `99.5–100.0%` at `N=16`), `looped-softmax` uniquely extrapolated to `100.0%` at `N=32, K=64`.
- **Claiming 2D `phase-1L` massively beats real `signed-1L`** — once confounds were removed, they tied closely (`signed-1L` led streaming `L=257` acc `91.7%` vs `89.3%`; `phase-1L` slightly edged `L=129` eval loss `0.120` vs `0.125`).

---

## 2. The Next Big Architecture: **Wave-LM v3 ("Tri-Algebraic Hybrid")**

Keep the **residual stream 100% real (`nn.Embedding + RMSNorm`, Tensor-Core friendly)**, and give it the **three distinct algebraic tools** that each proved unbeatable on their axis:

```text
Input Tokens ──► Standard Real Embedding + RMSNorm  (no complex wrapper!)
                       │
      ┌────────────────┴──────────────────────────────────────┐
      │   Recurrence Layer (3×): 3-Way Mixed Scan             │
      │     • 1/3 positive scalar decay  (counters, memory)   │
      │     • 1/3 U(1) / 2x2 rotation    (parity, mod-k)      │
      │     • 1/3 SU(2) unit-quaternion  (non-abelian order!) │
      │     (All O(log L) parallel prefix scans, exact norm!) │
      └────────────────┬──────────────────────────────────────┘
                       │
      ┌────────────────┴──────────────────────────────────────┐
      │   Attention Layer (1×): Dual-Head Softmax + Signed-1L │
      │     • Half heads: fused-SDPA NoPE/RoPE softmax        │
      │       (exact lookup, MQAR, multi-hop propagation)     │
      │     • Half heads: signed 1/L cosine attention         │
      │       (native contradiction cancellation & tallying)  │
      └────────────────┬──────────────────────────────────────┘
                       │
      Optional Test-Time Loop: Weight-tie block × K steps
      with stimulus injection inj([x, x0]) (for hard logic!)
```

### Why This Beats Everything We Built Before (AND Why It's Hardware-Clean!)
1. **Zero `ComplexEmbedding` / `ComplexRMSNorm` tax** — native BF16/FP16 real tensors.
2. **`SU(2)` unit quaternions** are isomorphic to our verified `expm_u2` (4 real floats, Hamilton product, surjective, exact `-1` eigenvalue, `O(log L)` associative scan!) — **~2× fewer FLOPs** than `2×2` complex matrices!
3. **Dual-head attention** stops forcing lookup heads (softmax `w ≥ 0`) and cancellation heads (signed `1/L`, `w ∈ [-1, +1]`) to fight over the same head rule — *exact same insight* that made 50/50 mixed-channel recurrence sweep 12-for-12!
4. **Weight-tied stimulus-injection loop** gives `K`-step test-time compute when constraints demand deep multi-hop propagation.

---

## 3. Completed v3 Milestones & Next Big Steps

### Completed on CPU (Commit `ac62815`)
- [x] **Benchmark `diff-transformer` (`Softmax₁ - λ·Softmax₂`, `arXiv:2410.05258`) vs. `signed-1L` / `signed-smooth` / `dual-attn`:** on `contradict_clean` (`mlp=0x`, 5 seeds × `1024` queries/seed), **`dual-attn`** beat `diff-transformer` across all 3 lengths (`L=257`: `89.3% / 0.268` vs `84.6% / 0.395`; low-data `L=129`: `87.1%` vs `84.8%`) and ran `~27–34%` faster.
- [x] **Run clean `role_bind_clean` (shortcut broken `100% → 55.5%`):** damped `SU(2)` (`tri+softmax` `38.0% / 1.541`, `wave-v3` `38.1%` at `L=100`) beat pure unitary `wave-v3-u` (`30.2%`) and doubled both pure-attention Transformers (`~18–19%`).
- [x] **Implement & benchmark `wave_v3.py` (`Tri-Algebraic Hybrid`):** exact parameter parity (`TriAlgebraicScan` `12,672 == RealMixedScan`), all 9 models pass causality (`0.00e+00`). `tri+softmax` beat `mix2+softmax` on `parity` (`90.5%` vs `84.7%`), `brackets` (`91.5%` vs `90.2%`), `role_bind_clean` (`38.0%`), and `group_s3` (`24.8%`). **Key finding:** in a `3:1` hybrid (1 attn layer = 4 heads), `wave-v3`'s 2-head softmax split lifted `brackets` (`93.0% ± 0.9%`) but starved `mqar` (`3.2%` vs `6.5–7.0%`).

### Next Steps (Colab GPU Roadmap)
1. **Archive v1 GPU baseline (optional):** run [`colab_wave_lm_benchmarks.ipynb`](colab_wave_lm_benchmarks.ipynb) once on Colab GPU for Run 3 TinyStories/fused-SDPA numbers.
2. **Build & run `colab_wave_lm_v3.ipynb`:** compare **`1:1` and `2:1` `tri + dual-attn`** (plus `3:1` with `3 softmax + 1 signed-smooth` head) vs `tri+softmax`, `transformer-nope`, and `diff-transformer` at **`1500+` steps** on `mqar`, `group_s3`, `role_bind_clean`, and `L=4×..8×` length extrapolation.
3. **Combined Stress Test ("One Model, All Skills"):** train *one* v3 checkpoint jointly on `parity`, `mod3`, `group_s3`, `brackets`, `contradict_clean`, `role_bind_clean`, and `mqar` — measuring sample efficiency (`N=256..1024`) and extrapolation.
4. **Bridge to real language reasoning (Colab GPU):** bAbI-style multi-hop entity/object QA, ProofWriter-style deduction with negation/contradictions, and nested code-scope tracking.
5. **Fused GPU kernel (conditional on Step 2–4 wins):** write a fused Triton/CUDA parallel scan for `scalar + U(1) + SU(2)` unit quaternions and benchmark wall-clock crossover vs fused SDPA.
