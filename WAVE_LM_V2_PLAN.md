# Wave-LM v2 Research Plan — From Particle Tokens to Wave Dynamics

> **Core Research Question**
>
> *"Can wave-space superposition, phase interference, binding, and norm-preserving dynamics do rule-learning, low-data generalization, contradiction cancellation, and iterative thinking that point-based Transformers can't?"*

This plan shifts **wave-lm** from chasing generic chat perplexity toward directly testing **quantum/wave analogies for language representation and reasoning**. We start from verified mechanisms in prior literature (`GHRR`, `AKOrN`, `PCT`, `QLM/CNM`, `LinOSS`, `Mamba-3`/`CKDA`), keep **strict real-valued controls** at every step (including a looped real Transformer!), and test **both** major tracks systematically — leaving room to simplify, combine, or surpass the source papers.

---

## 1. The 5+1 Capability Axes (What Wave-LM Must Test)

Instead of judging models by one accuracy number at `L=64`, evaluate every architecture on the specific capabilities where wave geometry *should* diverge from point-based Transformers:

| Axis | Core Question | Tasks | Why Point/Softmax Baselines Struggle |
| :--- | :--- | :--- | :--- |
| **1. Low-Data Rule Learning** *(sample efficiency)* | How few training examples are needed to reach `95%` accuracy? | `parity`, `mod3`, `mod5`, `S_3` group composition at `N = 64, 256, 1024, 4096` examples (with MLP size ablated) | Dot-product lookup + large MLPs memorize examples instead of learning the group action |
| **2. Extreme Extrapolation** | Does the model learn an *invariant operator* or a length-specific shortcut? | Train at `L=32`, evaluate zero-shot at `L=64, 128, 256, 512, 1024` (`16×–32×`) | Softmax + RoPE often drifts past `2–4×` training length |
| **3. Superposition & Binding** | Can a fixed-size wave state hold order-sensitive relational facts *without* re-reading the transcript? | Multi-hop role-filler binding (*"Alice gave key to Bob; Bob gave ring to Eve → who holds key?"*), non-commutative order (`A→B` vs `B→A`), scaled pair count `M = 2..16` | Pure additive vectors suffer crosstalk; commutative binding loses order |
| **4. Interference & Cancellation** | Can contradictory evidence **cancel out directly** before collapsing to a decision? | Signed evidence cancellation (`+A, -A, +B → B`), noisy parity/constraint chains, late-clue garden-path disambiguation | Nonnegative probabilities (`p ≥ 0`, softmax) cannot natively subtract or cancel |
| **5. Iterative Wave Thinking** *(test-time compute)* | Does running the *same* shallow wave block for more steps at test time solve harder puzzles? | Train at `K=4` settling steps → evaluate at `K=4, 8, 16, 32` on graph 2-coloring, 2-SAT constraint propagation, multi-hop reachability, deeper nested brackets | Feedforward Transformers have fixed depth per token unless generating CoT scratchpad tokens |
| **6. Control: Exact Recall** | Remember the copying wall so we know where sparse attention stays necessary | `mqar` (`M=8, 16`) | Pure fixed-state waves are information-theoretically bounded on verbatim lookup |

---

## 2. Starting Architecture Tracks (Grounded in Prior Papers)

We test **two distinct research tracks** independently, plus their synthesis, against exact parameter-matched real baselines.

### Track A — True Phase Interference & Non-Commutative Binding
**Reference papers:** `GHRR` (*Yeung et al., arXiv:2405.09689*), `PCT` (*Hioki, arXiv:2605.10123*), `QLM/CNM` (*Sordoni et al. 2013; Li et al. 2019*).

What fixes our v1 limitation (`wave_lm.py` threw away `Im(<q, k*>)` and used only real scalar weights):
1. **Full Complex Phase-Transport Attention (`PhaseTransportAttention`):**
   - Preserve the *full* complex alignment `⟨q, k*⟩` (both magnitude and relative phase `Δφ`) instead of only `Re(⟨q, k*⟩)`.
   - Transport value phases via `v · e^{i Δφ}` (or full complex-gated aggregation) so opposing clues produce **true destructive cancellation** inside the attention sum.
2. **Commutative vs. Non-Commutative Binding:**
   - **Control — Commutative FFT-HRR:** circular convolution via zero-padded FFT (`F(a ⊛ b) = F(a) ⊙ F(b)`), reusing our strictly-causal FFT helper.
   - **GHRR-style Non-Commutative Binding:** block-diagonal `2×2` (or small `m×m`) **unitary/quasi-unitary complex matrices** per channel so `bind(A, B) = A @ B ≠ B @ A` while preserving norm (parameterized via polar/Cayley/Givens rotations).
3. **Readout / Collapse Ablation (`QLM/CNM`-inspired):**
   - Compare linear `[re, im]` collapse vs. Born-like energy `|ψ|²` vs. combined `[re, im, |ψ|]` (never assume pure `|ψ|²` wins — it discards phase sign!).

### Track B — Norm-Preserving Oscillatory Dynamics & Iterative Settling
**Reference papers:** `AKOrN` (*Miyato, Löwe, Geiger, Welling — ICLR 2025 Oral*), `LinOSS` (*Rusch & Rus, 2024*), `Mamba-3` / `CKDA` (2026).

1. **50/50 Mixed-Channel Anchor:** Carry over Run 2's unanimous 12-for-12 win — keep half channels as steady memory/anchors and half as oscillatory/rotational states.
2. **Norm-Preserving Oscillators:** Constrain rotational eigenvalues near `|λ| = 1` (Cayley / symplectic / sphere projection) so phase structure survives hundreds of sequence steps or dozens of settling iterations without vanishing.
3. **Kuramoto-Style Coupled Wave Block (`KuramotoWaveBlock`):**
   - Each token/concept state `z_i` evolves on a unit sphere (or product of spheres `S^(m-1)`):
     $$\dot{z}_i = \omega_i z_i + \Pi_{T_{z_i}}\!\left(c_i + \sum_j J_{ij} z_j\right)$$
     where `ω_i` is skew-symmetric (natural rotation frequency), `c_i` is the input stimulus, `J_{ij}` is learned/attention coupling, and `Π` projects onto the tangent plane (exact norm preservation!).
   - **Test-time compute:** Train with `K=4` unrolled Euler/midpoint steps; evaluate at `K=4, 8, 16, 32` steps, with an optional **energy-based voting** readout across random phase initializations (`AKOrN`-style).

### Track C — Unified Wave Reasoner (Potential Synthesis Beyond Prior Papers)
Only after Tracks A and B are individually characterized:
- **GHRR binding** builds order-sensitive, superposed propositions (role ⊗ filler).
- **Phase-transport interference** lets consistent clues amplify and contradictory clues cancel.
- **Kuramoto/unitary wave settling** iterates constraints to a low-energy coherent state (`K` test-time steps).
- **Optional sparse/windowed attention** provides verbatim pointer recall (Axis 6) when exact copying is needed.
- **Key novelty candidate:** combine **adaptive wave halting** (stop iterating when phase energy converges instead of fixed `K`) + **multi-scale frequency bands** (fast local syntax vs. slow global semantics, inspired by emergent RoPE wavelets / WaveletGPT).

---

## 3. Mandatory Controls (So Results Cannot Fool Us)

Every new wave mechanism must face its **exact real-valued twin** at matched parameter count:

| Wave Arm | Mandatory Control Twin | What the Pair Isolates |
| :--- | :--- | :--- |
| `track-a-ghrr` (non-comm. binding) | `track-a-hrr` (comm. FFT-HRR) **and** `real-mix+softmax` | Non-commutativity vs. plain binding vs. real hybrid |
| `phase-transport` (`v · e^{iΔφ}`) | `real-mix+sigmoid` (real cosine gate) | True phase cancellation vs. non-competing gating |
| `track-b-kuramoto` (`K` settling steps) | **`looped-transformer`** (weight-tied real Transformer run `K` steps!) | Phase-oscillator dynamics vs. simply looping a real network |
| All Track A/B/C arms | **MLP-size ablation (`0×`, `1×`, `4×` FFN width)** | Proves the *wave geometry* does the reasoning, not a large real MLP |

---

## 4. Staged Roadmap & Decision Gates

### Stage 0 — Close Out v1 Baseline (Colab GPU, 1 session)
- Push commit `0fbecc7` (+ updated docs) and run [`colab_wave_lm_benchmarks.ipynb`](colab_wave_lm_benchmarks.ipynb) once as **Run 3**.
- Answers the remaining v1 question (`cplx-mix+pct` vs `real-mix` on `mqar-128`, `L=256`, TinyStories BPB, fused-SDPA speed) and freezes v1 cleanly.

### Stage 1 — Build v2 Modules & Diagnostic Tasks (Local CPU)
Keep `wave_lm.py`, `benchmarks.py`, and `runs/run2_*.json` **frozen** for reproducibility. Add:
- `wave_v2.py` — `PhaseTransportAttention`, `HRRBinding`, `GHRRBinding`, `KuramotoWaveBlock`, `LoopedRealTransformer` (control), configurable `mlp_mult in {0, 1, 4}` and readout mode (`linear | born | hybrid`).
- `tasks_v2.py` — `role_bind` (multi-hop non-commutative), `contradict` (signed cancellation + distractors), `graph2color` / `sat2_mini` (constraint satisfaction), `group_comp` (`mod5`, `S_3`), plus sample-efficiency dataset slicing (`N`).
- `bench_v2.py` — Multi-seed runs, sample-efficiency curves (`N`), extreme extrapolation (`L_eval` up to `1024`), test-time `K`-scaling (`K=4,8,16,32`), MLP ablation, energy/norm logging, JSON export.
- **Unit test gate before any training:**
  1. Strict causality (`0.00e+00` leak) on all causal/AR variants.
  2. Non-commutativity check: `‖bind(A, B) - bind(B, A)‖ > 0` for `GHRR`, `≈ 0` for `HRR`.
  3. Norm preservation: `|‖z_K‖ - ‖z_0‖| < 1e-5` across `K=64` Kuramoto steps.
  4. Exact destructive cancellation: `phase_transport` with `Δφ = π` cancels identical values to `≈ 0`.
  5. Exact parameter parity across matched pairs.

### Stage 2 — Head-to-Head Screening (Tracks A & B vs. Controls)
Run **3–5 seeds** on each decisive axis (fast small models locally on CPU; larger sweeps & `L=1024` on Colab GPU):
1. **Run 4A (Binding & Cancellation):** `transformer`, `real-mix+softmax`, `real-mix+sigmoid`, `track-a-hrr`, `track-a-ghrr`, `phase-transport` on `role_bind`, `contradict`, and `mqar-64` across `mlp_mult = 0, 1, 4`.
2. **Run 4B (Iterative Wave Thinking):** `transformer` (fixed depth), `looped-transformer` (`K` steps), `track-b-kuramoto` (`K` steps + energy voting) on `graph2color`, `sat2_mini`, `brackets` (deep), and `parity`/`mod5` (`L_train=32 → L_eval=512`).
3. **Run 4C (Sample-Efficiency Curves):** Sweep `N = 64, 256, 1024, 4096` training sequences on `parity`, `mod3`, `S_3`, `role_bind`, and `contradict` to plot examples-to-95%-accuracy.

### Stage 3 — Synthesis, Simplification & Discovery
- Take only the mechanisms that **beat their real twins** in Stage 2.
- Combine into **Track C** and run targeted ablations:
  - Fixed `K` vs. **energy-convergence adaptive halting** (dynamic thinking time per input).
  - Single-frequency vs. **multi-scale frequency bands** (local fast oscillators + global slow oscillators).
  - Linear vs. Born vs. hybrid collapse readout.
  - Pure wave vs. minimal sparse pointer layer for verbatim recall.
- Document any unexpected failure modes or emergent behaviors (e.g., phase-locking clusters, spontaneous frequency specialization, failure boundaries) — negative findings are just as valuable as wins.

### Stage 4 — Bridge Back to Natural Language Reasoning
Only after a wave mechanism wins decisively on Stages 2–3, evaluate on **structured real-language tasks** (not generic chat PPL):
- **Coreference & role-binding QA** (bAbI-style multi-hop entity/object tracking).
- **Garden-path / syntactic ambiguity** & late-negation disambiguation.
- **Deductive logic with contradictions** (mini ProofWriter-style).
- **Code structure tracking** (nested scopes, matching delimiters, variable aliasing across long files).

---

## 5. Strict Falsification / Pivot Criteria

| Hypothesis | Pass Bar (Keep & Push Deeper) | Kill / Pivot Trigger |
| :--- | :--- | :--- |
| **GHRR non-commutative binding** | Beats both `track-a-hrr` and `real-mix+softmax` on `role_bind` (or uses `≥ 3×` fewer samples) at `mlp_mult ≤ 1` | Ties/loses to commutative HRR or real hybrid across seeds → drop matrix binding |
| **Phase-transport cancellation** | Beats `real-mix+sigmoid` on `contradict` with cleaner out-of-distribution generalization | Ties `real-mix+sigmoid` → keep simpler real cosine gating |
| **Kuramoto iterative wave thinking** | Monotonically improves as `K: 4 → 8 → 16 → 32` **and** beats `looped-transformer` at matched FLOPs/params | Flat/degrades with `K`, or loses to `looped-transformer` → drop Kuramoto coupling |
| **Wave sample efficiency** | Reaches `95%` accuracy in meaningfully fewer examples **or** extrapolates `≥ 8×` training length cleanly | Matches real Transformer only at large `N` and `L_train` → inductive bias isn't paying off |

---

## 6. Recommended First Coding Session
Start with **Stage 1's minimal vertical slice** (small enough to run and verify on CPU in one sitting):
1. Build `wave_v2.py` with `HRRBinding`, `GHRRBinding`, `PhaseTransportAttention`, `KuramotoWaveBlock`, and `LoopedRealTransformer` + the 5 unit tests.
2. Build `tasks_v2.py` with `role_bind`, `contradict`, and `sat2_mini`.
3. Run a quick 3-seed CPU comparison to see the very first real signal from **both Track A and Track B** side by side.
