# Design notes

**Model name: Instinct-Reflect (IR) v1** (user-named 2026-10-26) — the combined
instinct + reasoning system described below and across the staged-experiment docs.

## Architecture direction (user-confirmed 2026-10-26): instinct + reasoning

The end-state system is a **two-mind pair that grows together**:

- **Instinct** — the trained d1 decision model *co-evolving with mini-AGI*:
  snap decisions (single forward pass, <100 ms) and continually
  learned/adjusted **outcome prediction**. Fast, cheap, always on, shaped by
  the loop's own trajectory stream. Its memory surface is lookup +
  continual weights: n-gram/PLE tables for facts (NGRAM_PLE_MEMORY doc),
  halt-row depth for compute allocation (PAR doc), TokenGate for what context
  it can afford to skim (INTEGRATION doc).
- **Reasoning — built ON mini-AGI, not a borrowed LLM (revised 2026-10-26,
  second pass).** The reasoner is a mini-AGI instance that does its
  **continual learning on the SAME trajectory byte stream** instinct learns
  from: one logger, two consumers (instinct = success-subset fine-tune set;
  reasoner = mini-AGI continual-reading stream via `render_stream()`;
  n-gram table writes = third, forward-only consumer). Shared stream is the
  compute-cost constraint: no separate data pipelines, no second corpus, no
  dual replay buffers. Off-the-shelf models (Qwen3.5-9B, Qwen4, d1 stock…)
  are **demoted to donor roles**: transplant source, distillation teacher,
  trajectory-generation bootstrap — they are what the reasoner is *made
  from*, not what the reasoner *is*. Consequence: the Phase C transplant is
  no longer a side experiment — it is the reasoner's critical path, since
  mini-AGI's trunk (~0.63 nats snapshot) must escape the toy regime via
  teacher initialization before the reasoner is useful.

**Natural-language-first requirements (user, 2026-10-26):**

1. **Explanations always available.** Every decision surface — instinct's
   pick and the reasoner's resolution alike — must be able to emit a
   natural-language rationale, requested via a chat-template-style parameter
   (e.g. `explain=true` / `rationale=inline`). Instinct keeps its no-decode
   fast path when `explain=false`; the reasoner is NL-native, so explanation
   is its default output, not an extra cost.
2. **NL generation supplements the decision head.** The reasoner does not
   rely solely on a scored-option head: it generates the decision outcome as
   text when useful — fallback when the head is undertrained or contested,
   cross-check when head-score and generated rationale disagree (that
   disagreement is itself a wake-signal feature), and author of the
   `reason`/`notes` fields logged into the stream.
3. **Customizable reasoning level.** Expose a `reasoning_level` control that
   maps onto real compute, not vibes:
   L0 reflex — d1 instinct head only, single pass, no decode;
   L1 skim — instinct + TokenGate budget K on long states;
   L2 deliberate — mini-AGI recurrent rows capped low (halt-calibrated via
     PAR-style progress supervision), head + short rationale;
   L3 reflect — full mini-AGI row budget (≤24), NL outcome generation,
     self-critique pass; escalate on head/generator disagreement or
     outcome-vs-prediction surprise.
   The same knob a user turns; calibration (confidence head) remains the
   automatic router between levels.

The growth loop between them: instinct acts → outcome lands → disagreement or
failure wakes reasoner → reasoner reflects and proposes → resolution is
logged as a scored trajectory → instinct fine-tunes on it (B1′ lane) and
mini-AGI reads the stream (B2 lane). Confidence calibration of the instinct
head is the router: it decides when reflection is worth its latency, so
"decision output shape" (open question 1) now explicitly includes a
*calibrated uncertainty* requirement, not just a pick.

This reframes B1′ vs B2 from competing backbones to *the two organs of one
animal at two maturities*: B1′ is instinct-as-shipped (fine-tuned d1-3B,
today's engine support); B2 is the reasoner-as-endgame (byte-level continual
mini-AGI, transplant-initialized, halt-calibrated, NL-first) — and the
byte-level shared stream is exactly why they co-evolve cheaply: d1
trajectories render straight into mini-AGI's byte stream, and mini-AGI's
improving trunk raises the quality of reflections instinct trains on.

## Why a decision model instead of a generative planner

The loop's hottest call is "given state S and candidates A…Z, pick one". A
generative 9B spends ~1-2 s decoding a rationale on the Halo iGPU. A d1-style
decision head answers in **one forward pass** — and since there is no decode
phase, the workload maps onto the Strix Halo's measured sweet spot exactly:
NPU prefill (2.3× faster TTFT) with zero decode. Latency target <100 ms means
the loop can afford thousands of micro-decisions per experiment.

## Backbone decision (decided 2026-10-08: B1′ primary; B1/B2 = backups)

**B1′ (PRIMARY) — fine-tune `LiquidAI/d1-3B` in place.** Verified live: d1-3B
is itself a fine-tune of `LiquidAI/LFM2.5-VL-3B` (arch
`Lfm2VlForConditionalGeneration`) wrapped in a `D1Model`/`SystemOne` scoring
head shipped as custom code (`modeling_d1.py`, `hybrid.py`, `lfm2_vl.py`,
`runner.py`). Standard safetensors + PyTorch → LoRA/PEFT fine-tuning with
`trust_remote_code` works on the staged ROCm 7.15 image; license is LFM Open
License v1.0 (Apache-style, Commercial-Use limit $10M revenue — irrelevant).
Head start: the base model already does single-forward candidate scoring, so
Phase B starts from decision-shaped weights, not a plain LM head.

The **vision tower is kept as an asset, not stripped.** Architecture intent
(user decision 2026-10-08): the fine-tuned decision model *augments the main
small model* — maximizing intelligence per parameter budget, and enabling
self-RL where the main model generates candidates and its own decision model
scores them. Multimodal state scoring (screenshots, plots, terminal renders)
fits that augmentation role; the VL stack stays trainable in place.

Entry tasks before the B-gate run:
1. Reproduce stock d1-3B `system_one()` scoring locally (transformers path) as
   the honest zero-shot baseline in the Phase B comparison table.
2. Check Unsloth/PEFT coverage of `lfm2_vl`; fall back to plain PEFT +
   `trust_remote_code` (expected to work).
3. Verify the GGUF export path accepts a retrained scoring wrapper
   (`LiquidAI/d1-3B-GGUF` exists for the stock head only). If export fails,
   serve the fine-tune via PyTorch on iGPU — note this drifts from the
   NPU-prefill-only ideal; measure before committing.

**B1 (backup) — LFM2.5-2.6B + fresh classification head.** Same family, text
only, day-one llama.cpp GGUF path; de-risks the schedule if B1′'s export or
VL-dead-weight issues bite.

**B2 — mini-AGI + halting-head decision (project-native).** The recurrent block
already emits a per-character halt probability; repurpose the final-row halt
score + a linear readout over the latent as the decision head. Adaptive depth
becomes calibrated compute: trivial decisions halt early, contested ones spend
rows. Byte-level means candidates need no tokenizer compatibility. Continual
learning means the model absorbs the trajectory stream *as it lives*, which is
the actual research goal — a model of *this lab's* decision distribution that
never needs a full retrain.

B1′ is primary; B2 remains the project-native long-term endgame (continual,
on-box) and B1 the schedule fallback. Run backups in parallel during Phase B
so the loop is never blocked on the primary.

## Transplant mechanics (Phase C)

mini-AGI trunk (from `vendor/mini-AGI/config.yaml`): `d_model=512`, 8 heads ×
64 dims, 2 dense prelude blocks + 1 recurrent block applied ≤24 rows, expert
pool MoE (`width=2048`, top-8). Qwen3.5-9B is a much wider dense transformer,
so "transplant layers" = **projection-fit initialization**:

1. **Calibration corpus**: the trajectory stream + a general slice (PG19-style)
   so the projection isn't decision-overfit. Byte-level model ↔ BPE teacher
   align at byte offsets; regress in teacher space, project down.
2. **Donor selection**: rank Qwen layers by CKA similarity to (a) the trained
   mini-AGI-undertrained reference and (b) each other; take the best-matching
   prelude/recurrent donors. Early Qwen layers → prelude blocks; a mid-stack
   layer with high reasoning-probe CKA → the recurrent block (it must serve 24
   reuses, so prefer layers with stable cross-depth representations).
3. **Expert seeding**: mini-AGI grows experts by *recombination* of existing
   ones. Seed the initial 64-expert pool with projected teacher MLPs (Qwen's
   SwiGLU FFNs fit directly — same activation family), giving the pool trained
   parts to recombine from day 0 instead of random init.
4. **Schedule**: freeze transplanted trunk, train heads + router on trajectories
   (this is the "fine-tune on successful trajectories" step) → unfreeze trunk at
   0.1× LR (mini-AGI's continual-learning constant) → normal continual reading.
5. **Ablation (the gate)**: equal-character-budget comparison vs random init on
   held-out trajectory choice accuracy + generic-lane perplexity.

Risk register: byte↔BPE alignment noise (mitigate: regress on pooled byte
windows); teacher width mismatch losing information (measure projection residual
before committing); mini-AGI is explicitly toy-level today (~0.63 nats held-out,
undertrained snapshot on HF) — the transplant is also our bet that a
teacher-initialized trunk escapes the toy regime faster.

## Reference systems

- mini-AGI — vendored; continual learning, paged expert pool, adaptive depth.
- Liquid AI d1 (d1-3B / d1-omni-600M) — decision-model shape, training recipe,
  Decision Index benchmark.
- LFM2/LFM2.5 — hybrid gated-conv + sparse-GQA backbone; GGUF/llama.cpp support.
- Qwen3.5 family (0.8B/4B/9B) — teacher source; 9B fits the Halo comfortably.

## Open questions

1. Decision output shape: pure classification head vs d1-style scored-option
   list vs mini-AGI halt-calibrated confidence. Phase B picks via eval.
2. Trajectory supply before the loop exists: bootstrap with the Hermes agent
   itself logging its own GPU-experiment decisions (Phase A doubles as data
   collection).
3. Does the NPU path (FastFlowLM) accept a custom decision head, or does the
   head stay on iGPU behind a llama.cpp-style prefill handoff? Measure in B.
