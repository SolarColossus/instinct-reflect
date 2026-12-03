# instinct-reflect

Two words, two lanes: **instinct** is the small decision model that answers the loop's hottest question — *which candidate action next?* — in a single forward pass; **reflect** is the reasoning lane a calibrated confidence router wakes only for the decisions instinct is unsure about. Together they form an autonomous research loop that trains itself on its own experience. The loop runs
experiments, and every decision it makes is logged as a trajectory: the state it saw, the candidate actions, the one it chose, what happened. Those trajectories are
the training set for a model whose only job is the loop's hottest call, "given this state and these candidates, which one next". The decision model answers in a
single forward pass instead of decoding a rationale, so the loop can afford thousands of micro-decisions per experiment. Around that core the project builds a
decision model targeted at under 100 ms per decision, a continually learning reasoner that reads the same trajectory stream, and a bootstrap that initialises that
reasoner from a larger teacher model rather than from scratch.

> **Status: work in progress.** The research loop, trajectory schema and specs run daily, but the models are early: the current milestone is the first clean
end-to-end training run with published measurements and benchmarks — throughput, loss curves, memory and decision-latency numbers do not exist as a standard suite
yet. Figures quoted in this README are upstream's own results or early probes recorded in the linked spec docs, and are labeled as such. Expect the architecture, the
numbers and the API to move.

> **Based on [mini-AGI](https://github.com/volotat/mini-AGI)**, a continually learning byte-level language model by Alexey Borsky, MIT licensed.

## What mini-AGI is

mini-AGI is the substrate this project is built on, and its properties are the reason the reasoner can keep learning on one consumer GPU.

- **Byte-level.** The alphabet is the 256 byte values plus a handful of structural markers (265 in total), so there is no tokenizer and no data type that needs a new
  vocabulary. Context is 4,096 characters.
- **Weights as files.** Every expert is a file on disk holding its weights and its own optimiser moments. A RAM cache and the card sit above disk, and only the
  experts a forward admits are resident, 32 at a time. Parameter count is bounded by free disk, not VRAM.
- **One recurrent block, adaptive depth.** Two dense prelude blocks, then one weight-shared recurrent block applied up to 24 times. A halting head scores every
  character at every row and stops it as soon as another row would not change the answer, with the PonderNet recipe inside training.
- **Per-application mixture of experts.** Each recurrent application selects its own top-8 experts from the shared pool, with no subject labels. New experts are
  recombined from existing hidden units, tried at a raised routing bias, and kept only if something keeps asking for them; experts nothing addresses are pruned.
- **Continual learning recipe.** The trunk (embeddings, attention, routers, halting head) runs at 0.1× the experts' learning rate. On the worst case, over a million
  consecutive characters of an unseen domain, that cuts forgetting of the eight known domains from +1.27 nats to +0.13 (97.3% retention) while learning the new domain
  faster, not slower.

Upstream calls the model toy-level today: about 0.56 nats per character held-out on its own mixture, trained end-to-end on a single 8 GB GPU. This project vendors a
pinned checkout (`vendor/mini-AGI` at `f2839b6`) and uses it as the base, not as a library of ideas.

## Architecture additions

| Addition | What it is | Spec |
|---|---|---|
| Decision-stream record gate | Keeps a post-decision reflection only if removing it changes the model's prediction of the decision, a counterfactual-shift test split at the subject median | `docs/S2A_RECORD_GATE_SPEC_20261114.md` |
| Unpruned expert-routed n-gram fact table | Append-only hashed 3-gram lookup injected after the prelude, gated by a scalar initialised to zero, never pruned, no balance loss | `docs/S2F_NGRAM_FACT_TABLE_SPEC_20261115.md` |
| Byte-lane trajectory shaping | Replaces the fixed 2,048-byte read advance with structure-aware cuts; shipped form is a fixed ~1,024-byte record segmentation | `docs/S2G_BYTE_LANE_SHAPING_SPEC_20261117.md` |
| Sentiment bonus | Up-weights sentiment-graded records 1.5× in the learning loss through per-byte sidecar weights; default off | `docs/S2H_SENTIMENT_BONUS_SPEC_20261117.md` |
| Decision head on the halting head (B2) | Reuses the per-character halt score plus a linear readout as the decision head, so adaptive depth *is* the decision mechanism | `docs/DESIGN.md`, `docs/PHASE_B_GATE_SPEC.md` |
| Qwen layer-transplant distillation init | Initialises a mini-AGI trunk from Qwen3.5-9B layers through fitted projections and CKA-ranked donors, then unfreezes at 0.1× | `docs/PHASE_C_RUNBOOK.md` |
| External-corpus training lanes S0–S3 | A rung ladder: reproduce upstream (S0), external corpus as reading lanes (S1), one architecture delta per run (S2), native-dominant mix (S3) | `docs/EXTERNAL_TRAINING_LANES_20261113.md` |

## The research loop and the trajectory schema

The loop is both the data source and, eventually, its own consumer. It runs one bounded experiment per tick, logs the decisions it had to make to get there, scores
them against what actually happened, and feeds the resulting stream back into training. One decision is one JSONL line, holding what the loop can honestly attest to
at write time.

A v1 row carries `id`, `ts`, `task`, `context`, `candidates` (id plus action), `choice`, `reason`, `outcome` (`ran`, `success`, `metric_delta`, `notes`) and `score`
in [0,1]. The score is a composite of outcome success and normalised metric delta, so a failed but informative decision can land mid-range. Candidates are shuffled at
training time, as in the d1 recipe.

Version 2 is additive and backward compatible, and adds what the instinct and reasoning split needs:

- `confidence` and `confidence_src`: the decision head's calibrated pick confidence, required once a calibrated model produces one, and the router input for
  escalation.
- `reasoning_level` in {L0, L1, L2, L3} plus `escalated_from`. L0 is a single pass with no decode; L1 adds a token-gate budget on long states; L2 caps recurrent rows;
  L3 spends the full row budget, generates the outcome as text and self-critiques. Level accounting audits whether the router starves or drowns the reasoner.
- `explain`, `rationale`, `rationale_src`: every decision surface can emit a natural-language rationale on request, without paying for it when it is not asked for.
- `outcome_pred` with `success_p`, `metric_delta_est` and `surprise`, the normalised gap between prediction and outcome. It is the wake signal for the reasoner and
  the training signal for the outcome-prediction head.
- `provenance` with `generator`, `stream_pos` (byte offsets in the rendered stream), `parent_traj`, `reflection_of` and `superseded_by`.
- `verification` with `status` in {verified, unverified, disputed}, `method` and `verified_at`. Only backend-metric or re-run confirmation grants `verified`;
  model-judged agreement tops out at `unverified`. Continual-lane readers filter on this field, the project's main defence against reflection poisoning.

The fine-tune set for the decision model is the subset above a score threshold. The mini-AGI continual lane consumes every row, rendered to bytes by `render_stream()`
with a stable field order so stored `stream_pos` offsets stay reproducible. Schema and readers live in `src/ar/`; field rules are in `docs/TRAJECTORY_SCHEMA_V2.md`.

Each stage has a gate rather than a date:

| Phase | Deliverable | Gate |
|---|---|---|
| A | Serving engine up; trajectory logger live | teacher generates valid decision JSONL |
| B | Decision model v0 fine-tuned on scored trajectories | beats stock model and prompt baseline on held-out choice accuracy at under 100 ms |
| C | Transplanted mini-AGI trunk, continually trained on the trajectory lane | transplant beats random init at equal character budget; no forgetting of prior lanes |
| D | Decision model drives the loop; trajectories feed back | loop runs unattended for at least one week |

## The decision model: B1′ and B2

The hot call is a choice among a handful of candidate actions, given a state. A generative 9B spends one to two seconds decoding a rationale on the target iGPU; a
scored-choice model spends one forward pass and no decode. That also maps onto a measured hardware asymmetry: prefill on the NPU is 2.3× faster to first token while
decode is 2.4× faster on the iGPU, and a decision model needs no decode at all. Latency is the design constraint here.

**B1′ (primary).** Fine-tune `LiquidAI/d1-3B` in place. d1-3B is itself a fine-tune of `LiquidAI/LFM2.5-VL-3B` wrapped in a `D1Model`/`SystemOne` scoring head, so
Phase B starts from decision-shaped weights rather than a fresh classification head. The fine-tune is LoRA/PEFT (r=8 is 12.8M trainable parameters, 0.41% of the
model) against standard safetensors. The vision tower stays: it lets the decision model score multimodal state such as screenshots, plots and terminal renders, and it
enables self-RL, where the main model proposes candidates and its own decision model scores them. The export path is llama.cpp's `D1Model` converter plus
`/v1/systemone`, which exists in llama.cpp master; a live convert-and-serve parity test is still pending.

**B1 (schedule fallback).** `LiquidAI/LFM2.5-2.6B` with a fresh classification head. Text only, day-one GGUF support, no vision stack, so the schedule cannot be
blocked by an export or VL problem in B1′.

**B2 (project-native endgame).** A mini-AGI instance whose decision head rides the existing halting head. The recurrent block already emits a per-character halt
probability; the final-row halt score plus a linear readout over the latent becomes the decision head. Adaptive depth then doubles as calibrated compute: trivial
decisions halt early, contested ones spend rows. Byte-level input means candidates need no tokenizer compatibility, and continual learning means the model absorbs the
trajectory stream as it lives. Structurally it is N forwards per decision and has no GGUF path today, so B2 cannot pass the Phase B serving gate; it is promoted only
by the Phase C transplant ablation.

Selection is by rubric: decision accuracy (30%), single-forward latency (25%), memory (10%), GGUF/NPU compatibility (20%) and continual-trainability (15%), with three
hard gates. At least 5,000 scored in-domain trajectories must exist before a run counts as a gate run rather than a smoke run; the fine-tune must serve with
`output_tokens == 0` semantics; and it must not lose the four stock sanity probes. A GO for B1′ requires a measured median under 100 ms on GPU and GGUF answer parity
of at least 98% against the transformers path.

Measured comparators are kept in the spec. Stock d1-3B passes 4/4 sanity probes with zero output tokens at a 627 ms median on CPU. A prompt-based 9B baseline scores
0.740 and 0.859 on the boot and loop slices of held-out decisions at 4.5 to 5.7 seconds per decision; an interim fine-tuned head scores 0.768 and 0.925 on the same
slices at 188 ms p50. Rubric and go/no-go conditions: `docs/PHASE_B_GATE_SPEC.md`; architecture rationale and the instinct/reasoning split: `docs/DESIGN.md`.

## The four S2 deltas

The external-corpus ladder tests one architecture change at a time against a fixed base. S0 reproduces the upstream recipe as a sanity check. S1 renders 2,455
external agent and session records into byte-stream subject folders, one folder per source, so the lane-share controller sees them separately. S2 is the delta rung:
each change forks the same frozen base weights, reads the same corpus at the same character budget, and is judged on a held-out window with a router-collapse guard.
S3 mixes the native corpus in as the majority source. Details, including the rule that every real decision point of each experiment is logged as a trajectory, are in
`docs/EXTERNAL_TRAINING_LANES_20261113.md`.

### 1. Decision-stream record gate

Each record splits into a base (task, context, candidates), a target (the chosen line) and a reflection (outcome, verification, score). The gate asks a counterfactual
question with the current frozen model: how much does the reflection change the model's prediction of the decision?

```
shift = NLL(target | base) − NLL(target | base + reflection)
gate  = |shift| / len(target)          # nats per character
```

The reflection is placed before the chosen line in the second variant, so the replay asks "given this reflection, how predictable is what the agent actually did".
Records at or above the subject's median keep their reflection; the rest keep base plus target with the reflection stripped. A median split is self-calibrating per
subject, fixes the kept fraction at 50% so a contrast cannot be explained by more or less text overall, and needs no tuned constant. Records without a reflection pass
through untouched. `docs/S2A_RECORD_GATE_SPEC_20261114.md`.

### 2. Unpruned expert-routed n-gram fact table

A lookup lane addressed by hashed local n-grams, placed after the last prelude block and before the recurrent core, so every row of every character reads it:

```
key_h(t) = poly_hash(tok[t-2 .. t], salt_h) mod S     # h = 1..H heads
v(t)     = sum_h T_h[key_h(t)]
x(t)    += g * RMSNorm(v(t))                          # gated injection
```

The configuration is frozen before the run: order 3, two heads with different salts, 32,771 slots per head, 512-dimensional rows, and a rolling polynomial hash that
uses only integer add, multiply and modulo. The gate scalar starts at exactly zero, so the step-0 forward is byte-identical to the base model and the tables begin
learning one optimiser step later. The table is append-only by construction: no eviction path, no balance loss (hash addressing has no softmax over rows to balance),
and the expert pool's own growth, pruning and balance term untouched. It adds 33.56M parameters, 16.3% of a 205M pool, and routes to AdamW rather than Muon. The
pruned-table arm (capped LRU at a quarter of the slots) exists only to quantify growth against recall, and only if the unpruned arm passes.
`docs/S2F_NGRAM_FACT_TABLE_SPEC_20261115.md`.

### 3. Byte-lane trajectory shaping

In the read trainer, the cursor advance is not a memory knob. Each character is re-forwarded roughly window/n times and contributes to that many consecutive updates,
so the advance length *is* the shape of the trajectory stream. A fixed 2,048-byte advance cuts the stream at positions with no relation to text structure. The delta
replaces it with a causal, uncertainty-snapped advance: the per-position expected NLL is stashed on the learn path, a dependency-free segmenter tracks a running mean
and standard deviation over the last 8,192 NLLs, and cuts after the first byte at least 1,024 positions from the last cut whose NLL exceeds mean + 1.5σ, with a forced
cut at 3,072. Advances stay in [1,024, 3,072], the cut plan uses only already-forwarded bytes, and the schedule, expert admission, balance ledger and learning-rate
governor are untouched.

The density confound is declared in the spec, because shorter segments also mean more updates per character. The pre-registered control uses structure-blind fixed
1,024-byte cuts, density-matched to the snapped arm. That control reproduced the gain (1.8996 against a 1.9231 threshold), so the verdict was density-led: the shipped
S3 form is a fixed ~1,024-byte record segmentation with the uncertainty-snap alignment component off. The snap module stays in the tree, config-selectable.
`docs/S2G_BYTE_LANE_SHAPING_SPEC_20261117.md`.

### 4. Sentiment bonus

A weighted mean replaces the flat mean in the ponder-weighted cross-entropy: `loss = (L.sum(0) * w).sum() / w.clamp_min(eps).sum()`, with
per-character weights of 1 or 1.5. The bonus applies inside sentiment-graded records and nowhere else, keeping that channel second-class by
construction. The weight map is a sidecar file of one uint8 per rendered byte, built offline from corpus bytes alone by matching the line prefix
`verification: sentiment`, then validated against the rendered stream length. The held-out path never passes weights, so the verdict metric is
unchanged, and with `weights=None` the code path is bit-identical to the base. Default off.

This is the delta that did not survive: the r8 arm failed on 2026-11-18, so the bonus is off for S3. The mechanism and the failed arm's pre-registered verdict tree
are in `docs/S2H_SENTIMENT_BONUS_SPEC_20261117.md`.

Dispositions going into S3: the record gate is on at its canonical keep-high setting; the n-gram table is on, with one VRAM poison watch item carried forward;
byte-lane shaping is on as the fixed-cut step-size knob; the sentiment bonus is off.

## Transplant: Qwen layers as a distillation-shaped initialization

Upstream's trunk is approximately 0.63 nats held-out and explicitly undertrained, so a teacher-initialized trunk is the bet that the reasoner escapes the toy regime
years earlier than random init would allow. The donor is Qwen3.5-9B, dense and well trained. The trunk is `d_model=512`, 8 heads of 64, two prelude blocks plus one
recurrent block reused up to 24 times, and an expert width of 2,048 with top-8 routing. The widths do not match, so this is not a copy of layers. It is a
projection-fit initialization.

1. Extract per-layer teacher hidden states over a calibration corpus: the trajectory lane plus a general slice, so the projection is not decision-overfit. Byte-level
   and BPE representations align at byte offsets.
2. Fit the trunk-to-teacher projection `W: R^d_qwen → R^512` by PCA or linear regression on teacher states, and record the variance kept per layer.
3. Rank donor layers by CKA similarity, to each other and to an undertrained reference, and initialise the prelude blocks and the recurrent block from the best
   matches. The recurrent block must serve 24 reuses, so stable cross-depth representations matter more than a single-layer fit.
4. Seed the initial expert pool with projected teacher MLPs. Qwen's SwiGLU FFNs share the activation family, so they land directly, and the pool has trained parts to
   recombine from on day zero.
5. Freeze the transplanted trunk, train heads and router on trajectories, then unfreeze at 0.1×, the continual-learning constant.
6. Gate the whole thing: transplanted init versus random init at equal character budget, on held-out trajectory choice accuracy and generic-lane perplexity. If it
   does not win, the project keeps random init and only the expert-pool seeding.

`calibrate` needs torch and transformers; `fit` and `apply` are numpy-only. Verified so far: a real fit on (33, 8192, 4096) teacher states with donors prelude [0, 1]
and recurrent layer 8 after a corpus refresh, variance kept 0.781–0.902 across 33 layers; and a clean create-and-apply roundtrip on a fresh 64-expert model with
provenance written atomically into the weights manifest. Donors are corpus-sensitive, so a re-fit requires a re-apply. `docs/PHASE_C_RUNBOOK.md`.

## Corpus and backfill

Training fuel comes from three places. Native trajectories are logged live by the loop. External records are mined from public agent and session corpora (2,455 rows
across agentinstruct, five swe-agent shards and session traces at the time of writing) and rendered as reading lanes, never as a second pipeline. Backfill recovers
additional native decisions from historical loop transcripts under a strict quality bar.

The backfill runbook is deliberately conservative, because a wrong row pollutes the training set while a rejected candidate costs nothing. A transcript yields a row
only if it shows a real fork with at least two viable actions reconstructable from the log, an outcome that later lines prove and that can be quoted, and a decision
that materially changed behaviour. Accepted rows are schema v2, `verification.status=verified` with `method=backfill-transcript-evidence`, timestamped at the original
decision time, capped at eight rows per session, and never padded toward a target count. A QC script asserts id uniqueness, an evidence quote of at least 20
characters with a resolvable source location, at least two candidates per row, no sentiment status, and no time travel. Expected honest yield is 150 to 400 rows.

A dedicated hourly backfill lane runs outside the main tick, gated by a flag, a lock, a user-activity check and a two-day freshness window (fresh logs are already
covered live). It takes up to three transcripts per session and still caps at eight rows. Row ids are deterministic, so lane and tick races waste at most one mining
pass and never double-write. `docs/NATIVE_BACKFILL_RUNBOOK.md`.

The gated export is `ar_log export --min-score 0.5`. S3 real runs require at least 500 scored native rows, a backfill pass with green QC, and a mix of native to
external of at least 2:1, with external kept as grounding remix and never the majority.

## Run placement

Nothing that compiles, trains or benchmarks runs on the orchestrator. The control host does git, logging, corpus bookkeeping and gate arithmetic; the work runs on
whatever machine is free, in a fixed order, and if nothing is free the step is held rather than run in the wrong place.

- **An idle always-on ARM Mac**, reached through a relay, first choice for multi-hour training and evaluation. It is idle more than 90% of the time, and multi-hour
  batches go through the relay so its idle gate applies.
- **The user's gaming PC**, reached through the same relay, spare cycles only. The contract is the relay's activity gate (no active user and at least 120 seconds
  idle); queued jobs simply wait, activity is never ignored, and runs stay short.
- **A shared CPU worker node** (12 cores, 30 GB, no torch) for CPU-heavy lanes. It self-gates rather than trusting the caller: it refuses when load average exceeds
  0.9× cores, runs niced on at most 8 cores, leaves the node's GPU to cluster workloads, and runs one job at a time.
- **The local AMD iGPU** (Strix Halo, unified memory) only when the hardware itself is the subject under test, such as a ROCm, iGPU or NPU measurement.

Relay jobs carry OS-portable runners that select `cuda`, `mps` or `cpu` by probe, because the queue has no OS targeting. Artifacts are uploaded and addressed by hash
before a job is enqueued, so the runner never depends on a network fetch mid-run. Collection happens on the next tick through a pending-state file: no step waits
in-session. The policy and its idle rules are in `docs/RUN_PLACEMENT_20261122.md`.

## Repository layout

```
src/ar/                  trajectory schema, logger, byte renderer, dataset
src/transplant.py        teacher calibration, projection fit, apply
src/train_decision.py    decision-model fine-tune harness, with teacher and latency probes
scripts/, docs/          loop control and enqueue helpers; design notes and spec docs
vendor/mini-AGI/         upstream checkout at f2839b6 (clone separately); runs/ not committed
data/                    schema + synthetic sample trajectories only
```

## License and attribution

Licensed under Apache-2.0. Copyright 2026 Zakaria Mohammed Belkhayat.

Builds on [mini-AGI](https://github.com/volotat/mini-AGI), MIT © Alexey Borsky. The vendored upstream tree keeps its own MIT license text; see `NOTICE`.
