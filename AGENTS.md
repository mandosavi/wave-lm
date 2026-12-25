# wave-lm — Project Context

Open research lab testing **wave- and rotation-inspired algebraic inductive biases for language reasoning** against standard `NoPE`/RoPE Transformers and Differential Transformers (`arXiv:2410.05258`). Licensed **Apache-2.0**.

## Key Files
- `README.md` — Public overview, hypothesis scorecard, rejection summary, Wave-LM v3 headline table, quickstart, and roadmap.
- `DECISION_LOG.md` — Transparent public log of every rejected idea, caught bug/shortcut, kept choice, and open question with exact rationale.
- `RESULTS.md` — Full chronological experiment log (v1 Runs 1–2, v2 Stage 1, independent Hydrogen XHigh audit, Round 2 confirmations, Wave-LM v3 Exps 1–3).
- `NEXT_ARCHITECTURE_PLAN.md` — Post-audit distilled Wave-LM v3 (`Tri-Algebraic Hybrid`) plan and updated GPU roadmap.
- `RESEARCH_AND_BLUEPRINT.md` — Literature survey (2013–2026: QLM/CNM, DisCoCat, GHRR, AKOrN, LinOSS, PCT, Mamba-3, CKDA, Dynamic Wave), hardware/math limits, and v1 falsification plan.
- `WAVE_LM_V2_PLAN.md` — v2 research plan (Track A `GHRR` + phase transport, Track B `AKOrN`/Kuramoto settling, mandatory controls, kill/pivot rules).
- `wave_lm.py` & `benchmarks.py` — Frozen v1 baseline (5-arm ablation, 3 mixed-channel arms, standalone models, causality/parity tests, cosine LR + warmup, multi-seed harness, scaling runner).
- `wave_v2.py`, `tasks_v2.py`, `bench_v2.py` — Frozen v2 Track A/B prototype (`PhaseTransportAttention`, `HRR`/`GHRR`, `Kuramoto`, `LoopedRealTransformer`) and diagnostic tasks.
- `exp_round1.py` & `exp_round2.py` — Audit-driven controls & fixes: `NoPE`/embedding 2×2 factorial, surjective `expm_u2` vs singular `cayley_u2`, clean `contradict_clean` (`0` ties, `0` leak) & `role_bind_clean` (shortcut broken `100% → 55.5%`), `1/L` & `1/deg` scaling, and `FairKuramotoEnergyLM`.
- `wave_v3.py` & `bench_v3.py` — **Current Wave-LM v3 (`Tri-Algebraic Hybrid`)**: real stream (`nn.Embedding + RMSNorm`), exact-parity `TriAlgebraicScan` (`22` scalar / `22` `U(1)` / `20` `SU(2)` unit quaternions = `12,672 == RealMixedScan`), `DiffTransformerAttention`, `Signed1LAttention`, `DualHeadAttention` (`50%` fused softmax + `50%` `signed-smooth 1/L`), unit tests, and Exps 1–3.
- `colab_wave_lm_benchmarks.ipynb` — Ready-to-upload Colab GPU notebook for frozen v1 Run 3.
- `runs/` — Structured JSON outputs (`run2_*.json`, `v2_*.json`, `v3_exp{1,2,3}_*.json`).

## Local Environment & Constraints
- **Python venv:** `/home/mandosavi/Work/wave-lm/.venv` (`uv`, Python `3.12.16`, **`torch==2.16.0+cpu`**).
- **Hardware:** Intel i5-10210U (4C/8T), 11 GiB RAM, **~11 GB free disk on `/` (96% full)**, NVIDIA **GeForce MX130 (`sm_50` Maxwell, 2 GB VRAM)** — no Tensor Cores, FlashAttention, Triton, or BF16. Modern `cu128`/CUDA-13 PyTorch wheels dropped `sm_50`.
- **Workflow:** Run small synthetic ablations locally on CPU; use **Google Colab** for CUDA/fused-SDPA scaling, longer `mqar`, and real-language reasoning benchmarks.
- **Git / GitHub:** Branch `main`, remote `origin` = `git@github.com:mandosavi/wave-lm.git` (public repo, **Conventional Commits + GPG-signed `-S` commits**, SSH-only pushes, verify via `git log -1 --show-signature`). Keep `.venv/` and `__pycache__/` untracked.

## Current Research State (Post-Wave-LM v3, Commit `ac62815`)
- **Retired after adversarial testing:** full `ComplexEmbedding + ComplexRMSNorm` residual stream (real stream won/tied), `cayley_u2` (eigenvalue `-1` singularity), `1/sqrt(L)` & `1/sqrt(deg)` scaling (`O(√L)` blowup), and perpetual-spin `KuramotoWaveBlock` (`looped-softmax` hit `100.0%` at `N=32, K=64` vs `73.2%` `kuramoto-energy-1deg`).
- **Validated survivors (all passed strict causality `0.00e+00`, unit tests, and exact param parity):**
  - **50/50 mixed-channel recurrence** (Run 2): 12-for-12 win across all 3 families × 4 tasks.
  - **Surjective `U(2)` / `SU(2)` non-commutative rotation (`expm_u2` / `quat_exp`):** `294` params hit `100.0%` (`loss 0.019`) on `S_3` at `L=16` and `96.4%` at `L=64` vs `U(1)`'s `45.0%` ceiling.
  - **Wave-LM v3 `dual-attn` (50% fused `softmax-nope` + 50% `signed-smooth 1/L`):** beat Microsoft's 2-map `diff-transformer` across all `contradict_clean` lengths (`L=257`: `89.3% / 0.268` vs `84.6% / 0.395`; low-data `L=129`: `87.1%` vs `84.8%`) and ran `~27–34%` faster.
  - **Wave-LM v3 `tri+softmax` (`scalar + U(1) + SU(2)` + `softmax`, `188k` params — `11k` fewer than Transformers):** best all-around `3:1` hybrid (`parity` `90.5%` vs `52.2%`, `mod3` `49.2%` vs `35.4%`, `brackets` `91.5%` vs `74.3%`, `role_bind_clean` `38.0%` vs `19.1%`, `group_s3` `24.8%` vs `22.3%`).
  - **Attention-budget trade-off:** in a `3:1` hybrid (1 attn layer = 4 heads), `wave-v3` (`2` softmax + `2` signed heads) lifted `brackets` to `93.0% ± 0.9%` (`0.223`) but starved `mqar` (`3.2%` vs `6.5–7.0%`). Pure 4-layer Transformers still lead `mqar` at 250 steps (`diff-transformer` `20.3%`, `transformer-nope` `17.7%`).

## Immediate Next Steps
1. Push latest commits (`git push`) to `origin/main` so the public repo and Colab stay in sync.
2. Build & run `colab_wave_lm_v3.ipynb` on a Colab GPU (T4/L4/A100): compare **`1:1` and `2:1` `tri + dual-attn`** (plus `3:1` `3 softmax + 1 signed` head) vs `tri+softmax`, `transformer-nope`, and `diff-transformer` at `1500+` steps on `mqar`, `group_s3`, `role_bind_clean`, and `L=4×..8×` extrapolation.
3. Run a **combined single-model** multi-skill test and bridge to **real language reasoning** (bAbI-style object tracking, ProofWriter-style negation/contradiction QA, nested code scopes).
4. Optional: run `colab_wave_lm_benchmarks.ipynb` once to archive the frozen v1 Run 3 TinyStories/fused-SDPA baseline.
