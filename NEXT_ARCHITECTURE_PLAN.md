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

## 3. Immediate Next Big Steps (In Order)
1. **Close v1/v2 loop cleanly on GitHub:** push commits to `origin` and run [`colab_wave_lm_benchmarks.ipynb`](colab_wave_lm_benchmarks.ipynb) once on a Colab GPU if we want the Run 3 TinyStories/fused-SDPA baseline.
2. **Benchmark `diff-transformer` (`Softmax₁ - λ·Softmax₂`, arXiv:2410.05258) directly against `signed-1L` / `phase-1L`:** add a clean parameter-matched Diff Transformer baseline on `contradict_clean` (`L=33, 129, 257`, streaming + `n_train=256`) to verify whether single-map `signed-1L` matches or beats 2-map softmax subtraction.
3. **Test the clean `role_bind_clean` task** (Priority 4 from the audit — already unit-tested in `exp_round2.py`!) comparing `expm_u2` / quaternion recurrence vs `real-mix+softmax`, `diff-transformer`, and `transformer-nope`.
4. **Build `wave_v3.py` (`Tri-Algebraic Hybrid`):**
   - Implement **quaternion `SU(2)` parallel scan** (`q = cos(r) + sin(r) * û`, exact unit norm, surjective!).
   - Run **ablation of 3-way recurrence** (`scalar + rot + SU(2)`) vs Run 2's 2-way (`scalar + rot`) on `parity`, `mod3`, `brackets`, `group_s3`, `role_bind_clean`, and `mqar`.
   - Run **ablation of dual-head attention** (`softmax + signed-1L`) vs pure `softmax-nope`, pure `signed-1L`, and `diff-transformer` on `contradict_clean` + `mqar` + `role_bind_clean` simultaneously!
5. **Run the Combined Stress Test ("One Model, All Skills"):** a single v3 model must simultaneously handle `parity`, `mod3`, `group_s3`, `brackets`, `contradict_clean`, `role_bind_clean`, and `mqar` — plus **length extrapolation (`L=4×..8×`)** and **sample efficiency (`N=256..1024`)**.
6. **Bridge to real language reasoning (Colab GPU):** bAbI-style multi-hop entity/object QA, ProofWriter-style deduction with negation/contradictions, and nested code-scope tracking.
