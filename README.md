# wave-lm

> **Core Research Question**
>
> *"Can wave-space superposition, phase interference, binding, and norm-preserving dynamics do rule-learning, low-data generalization, contradiction cancellation, and iterative thinking that point-based Transformers can't?"*

This project is **not** trying to build a better chatbot — standard Transformers already excel at that. It is an open, falsification-driven lab exploring **wave- and rotation-inspired algebra for language reasoning**:

> **Current Mental Model (Wave-LM v3):** tokens enter as discrete **particles** (`nn.Embedding`), evolve through **3 parallel geometric channels** (**fade** `scalar` + **2D spin** `U(1)` + **3D twist** `SU(2)` unit quaternions) read by **spotlight (`softmax`) + cancel (`signed-1L`) attention**, and collapse back to discrete **particles** at the output.
>
> *(Honest note: on classical hardware these are wave/rotation-inspired algebraic inductive biases — not literal quantum entanglement.)*

---

## Hypothesis Scorecard (After v1 → v2 → Audit → v3)

| Claim Tested | Status | Key Evidence |
| :--- | :---: | :--- |
| **Rule-learning & low-data generalization** | **Holding ✅** | `tri+softmax` (`188k` params) beat Transformers (`199k`) on `parity` (`90.5%` vs `52.2%`), `mod3` (`49.2%` vs `35.4%`), `brackets` (`91.5%` vs `74.3%`), and `role_bind_clean` (`38.0%` vs `19.1%`). Surjective `SU(2)` `expm_u2` (`294` params!) hit `100.0%` on `S_3` (`L=16`) and `96.4%` at `L=64` vs `U(1)`'s `45.0%` ceiling. |
| **Contradiction / evidence cancellation** | **Holding ✅** | `dual-attn` (50% fused `softmax-nope` + 50% `signed-smooth 1/L`) **beat Microsoft's 2-map `diff-transformer` (`arXiv:2410.05258`) across all 3 lengths** on clean `contradict` (`L=257`: `89.3% / 0.268` vs `84.6% / 0.395`) and ran **`~27–34%` faster**. |
| **Full complex residual stream (`ComplexEmbedding`)** | **Falsified ❌** | Plain real `nn.Embedding + RMSNorm` consistently tied or beat complex wrappers once confounds were removed. |
| **Coupled oscillator settling (`Kuramoto` / AKOrN)** | **Falsified ❌** | Even after fixing 4 audit bugs (`kuramoto-energy-1deg`: `99.5–100%` at `N=16`), plain `looped-softmax` uniquely extrapolated to `100.0% (0.002)` at `N=32, K=64`. |
| **Combined recall (`mqar`) + real language reasoning** | **Open ⏳** | `3:1` hybrids still trailed 4-layer Transformers on `mqar` at 250 steps (`6.5%` vs `17.7–20.3%`). Next GPU milestone tests `1:1` / `2:1` layouts + longer training + real-text reasoning QA. |

---

## Wave-LM v3 Headline Results (CPU, Multi-Seed, Exact Parity)

| Task | `transformer-nope` *(~199–207k)* | `diff-transformer` *(2 softmax maps)* | `mix2+softmax` *(2-way, ~188k)* | **`tri+softmax`** *(3-way, ~188k)* | **`wave-v3` / `dual-attn`** *(3-way + dual)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`contradict_clean`** *(stream `L=129 / 257`, `mlp=0x`)* | `94.0% / 88.2%` | `92.6% / 84.6%` | — | — | **`dual-attn`: `96.1% / 89.3%`** (`0.108 / 0.268`) |
| **`contradict_clean`** *(low-data `n=256`, `L=33 / 129`)* | `95.0% / 85.7%` | `94.2% / 84.8%` | — | — | **`signed-smooth`: `98.2%` / `dual-attn`: `87.1%`** |
| **`role_bind_clean`** *(`L=52 / 100`, chance `16.7%`)* | `19.1% / 18.8%` | `19.9% / 17.9%` | `37.6% / 37.8%` | **`38.0% / 37.9%`** (`1.541`) | **`37.1% / 38.1%`** |
| **`parity`** *(`L=64`, chance `50%`)* | `52.2%` (`0.677`) | `52.0%` (`0.677`) | `84.7%` (`0.343`) | **`90.5%`** (**`0.197`**) | `85.0%` (`0.285`) |
| **`mod3`** *(`L=64`, chance `33.3%`)* | `35.4%` (`1.082`) | `35.4%` (`1.079`) | **`52.9%`** (**`0.855`**) | `49.2%` (`0.885`) | `40.1%` (`1.002`) |
| **`group_s3`** *(`L=32`, chance `16.7%`, 250 steps)* | `22.3%` (`1.699`) | `22.8%` (`1.694`) | `24.7%` (`1.629`) | **`24.8%`** (`1.631`) | `24.3%` (`1.642`) |
| **`brackets`** *(`L=64`, chance `12.5%`)* | `74.3%` (`0.670`) | `73.2%` (`0.693`) | `90.2%` (`0.285`) | `91.5%` (`0.253`) | **`93.0% ± 0.9%`** (**`0.223`**) |
| **`mqar`** *(`L=64`, chance `3.1%`, 250 steps)* | `17.7%` (`2.441`) | **`20.3%`** (**`2.253`**) | `7.0%` (`3.337`) | `6.5%` (`3.355`) | `3.2%` (`3.469`) |

*(See [`RESULTS.md`](RESULTS.md) for the complete experiment log — Runs 1 & 2, Stage 1 v2, independent **Gemini Hydrogen XHigh** audit findings, Round 2 confirmations, and all Wave-LM v3 ablations.)*

---

## What's Inside

| File | Purpose |
| :--- | :--- |
| [`wave_v3.py`](wave_v3.py) & [`bench_v3.py`](bench_v3.py) | **Wave-LM v3 (`Tri-Algebraic Hybrid`)**: real stream, exact-parity 3-way `scalar + U(1) + SU(2)` unit-quaternion scan, `DiffTransformerAttention` baseline, `Signed1LAttention`, `DualHeadAttention`, unit tests, and v3 benchmarks. |
| [`NEXT_ARCHITECTURE_PLAN.md`](NEXT_ARCHITECTURE_PLAN.md) | Distilled v3 architecture scorecard, completed milestones, and GPU roadmap. |
| [`RESULTS.md`](RESULTS.md) | Full chronological experiment log (v1 Runs 1–2, v2 Stage 1, independent audit, Round 2 confirmations, v3 Exps 1–3). |
| [`RESEARCH_AND_BLUEPRINT.md`](RESEARCH_AND_BLUEPRINT.md) | Literature survey (2013–2026: QLM/CNM, DisCoCat, GHRR, AKOrN, LinOSS, PCT, Mamba-3, CKDA, Dynamic Wave), hardware limits, and original falsification matrix. |
| [`WAVE_LM_V2_PLAN.md`](WAVE_LM_V2_PLAN.md) | v2 plan covering Track A (`GHRR` + phase transport) & Track B (`AKOrN`/Kuramoto settling) with kill/pivot rules. |
| [`wave_lm.py`](wave_lm.py) & [`benchmarks.py`](benchmarks.py) | Frozen v1 baseline (`5-arm` ablation, `50/50` mixed-channel arms, standalone models, causality checks, scaling harness). |
| [`wave_v2.py`](wave_v2.py), [`tasks_v2.py`](tasks_v2.py), [`bench_v2.py`](bench_v2.py) | Frozen v2 Track A/B modules (`PhaseTransportAttention`, `HRR`/`GHRR`, `Kuramoto`, `LoopedRealTransformer`) and diagnostic tasks. |
| [`exp_round1.py`](exp_round1.py) & [`exp_round2.py`](exp_round2.py) | Audit follow-ups: 2×2 `NoPE`/embedding controls, surjective `expm_u2` vs `cayley_u2`, clean `contradict`/`role_bind`, `1/L` & `1/deg` fixes, `FairKuramotoEnergyLM`. |
| [`colab_wave_lm_benchmarks.ipynb`](colab_wave_lm_benchmarks.ipynb) | Ready-to-upload Colab GPU notebook for v1 Run 3 (longer `mqar`, `L_eval=256`, TinyStories BPB/PPL, fused-SDPA scaling). |
| [`runs/`](runs) | Structured per-seed JSON outputs from Run 2, v2, Round 2, and v3 experiments. |
| [`requirements.txt`](requirements.txt) | Minimal dependencies (`torch>=2.2.0`). |

---

## Quickstart (CPU)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu

# 1. Wave-LM v3 unit tests (causality, SU(2) eig -1, quat scan, exact param parity, DiffAttn)
python bench_v3.py --verify-only --device cpu

# 2. Reproduce v3 benchmarks
python bench_v3.py --exp 1 --seeds 42 123 456 789 1337 --device cpu   # DiffAttn vs signed-1L vs dual-attn
python bench_v3.py --exp 2 --seeds 42 123 456 --device cpu            # role_bind_clean
python bench_v3.py --exp 3 --seeds 42 123 456 --device cpu            # multi-skill suite

# 3. Frozen v1 baseline causality & ablation
python benchmarks.py --suite all --verify-only --device cpu
python benchmarks.py --suite full-ablation --task parity --steps 250 --seeds 42 123 456 --device cpu
```

## Roadmap

1. **Close v1 GPU baseline:** run [`colab_wave_lm_benchmarks.ipynb`](colab_wave_lm_benchmarks.ipynb) on Colab GPU (T4/L4/A100).
2. **Build `colab_wave_lm_v3.ipynb`:** test **`1:1` and `2:1` `tri + dual-attn`** layouts (plus `3:1` with `3 softmax + 1 signed-smooth` head) vs `tri+softmax`, `transformer-nope`, and `diff-transformer` at **`1500+` steps** on `mqar`, `group_s3`, `role_bind_clean`, and length extrapolation (`L=4×..8×`).
3. **Combined single-model training:** test whether *one* `wave-v3` checkpoint can learn all skills jointly (state tracking + cancellation + non-abelian order + exact recall).
4. **Bridge to real language reasoning:** bAbI-style multi-hop entity/object QA, ProofWriter-style deduction with negation/contradictions, and nested code-scope tracking.
5. **Fused GPU kernel (if `tri + dual-attn` wins at scale):** Triton/CUDA associative scan for `scalar + U(1) + SU(2)` unit quaternions against fused SDPA.

## License

Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).
