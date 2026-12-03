# S2g — uncertainty-snapped cursor advance as byte-lane trajectory shaping (2026-11-17)

Rung S2 delta #3 of `docs/EXTERNAL_TRAINING_LANES_20261113.md`, spec-first per
the S2A/S2F precedent. Prior: RESEARCH_LOG 2026-11-13 item 1 ADOPT
(arXiv:2610.05978: generation uncertainty concentrates at learned structure
boundaries; boundary chunking is BLT's mechanism) and 2026-11-17 item 4
(Cartesia H-Net: learned byte grouping is a first-order training lever).
Contrast target is the CANONICAL base `weights_s2f_r6_20261116` (S2e q62.5
gate + delta #2 fact table + reclaim shim; after 1.9852 ± 0.0537). One
variable: HOW the reading cursor advances. Model, corpus, optimizer, gate
config, probes and caps are inherited from r6 unchanged.

## Mechanism, made concrete against the real read path

The `read` trainer advances a cursor through each subject file
(`minagi/stream.py::FileReader`); every step re-forwards the whole window
(context ≈ 2,050) ending at the cursor and learns all of it. The advance
length `n` is the fixed `training.chunk = 2048`. In this architecture `n` is
not a memory knob — it is the SHAPE of the trajectory stream: each character
is re-forwarded ≈ R/n times and contributes to ≈ R/n consecutive updates
(stream.py: "THE COST IS ARITHMETIC"). Fixed-2048 cuts the byte stream at
positions with no relation to text structure.

S2g replaces the fixed advance with a **causal uncertainty-snapped advance**:

- `RecurCoder.forward` stashes the per-position expected NLL
  (`per_char = L.sum(0)`, the ponder-weighted CE BEFORE the halt-KL term) on
  the learn path when the segmenter is armed. `FileReader.step` copies
  `model.per_char[0, -n:]` into `self.new_nll` — the NLLs of exactly the
  characters this step pulled into the window.
- A pure, stateful, dependency-free module `minagi/segmenter.py` walks the
  newest NLLs with a cursor-distance counter:
  - running stats: mean/std over a deque of the last `win = 8192` NLLs;
  - the first position at distance ≥ `min_len = 1024` from the last cut with
    `nll > mean + z*std` (`z = 1.5`) closes a segment — the cut lands AFTER
    the spike byte, i.e. the uncertain transition is charged to the segment
    that ends there (a cut BEFORE the spike needs lookahead; rejected);
  - a spike closer than `min_len` is ignored (segment floor);
  - no spike by `max_len = 3072` ⇒ forced cut at `max_len`;
  - file tail ⇒ remaining chars. `n` ∈ [1024, 3072] always; expected mean
    ≈ 1.8–2.0k for a spiky stream (reported).
- The cut plan is computed from already-forwarded NLLs only (causal), and
  applied to subsequent advances; it never reorders or reweights tokens.
- `lane.open(...)` / `sched.missed` / peek keep `args.chunk` accounting (the
  schedule is length-blind); the visit's char count sums actual advances.
- Expert admission (`r.peek()`), balance ledger, LR governor, probe/watch and
  the reclaim shim are untouched — single-delta rule.

Feature flag: config section `segmenter: {enabled, z, min_len, max_len, win}`,
default OFF ⇒ `n = chunk` and the read loop is byte-identical to r6
(guarded by the same-checkpoint OFF-arm smoke). Runs with
`MINAGI_CONFIG=config_s2g.yaml` (engram ON same frozen order/heads/slots +
segmenter ON).

Known confound, declared: the arm also changes STEP DENSITY (if mean n < 2048
each character gets more updates and more re-forwards). The falsification
control is arm r7b `segmenter.mode=random`: n drawn uniform-[1024, 3072] with
the file tail clamped — identical density profile, structure-blind cuts.
r7b is enqueued only if r7 is PASS or NEUTRAL (one rung per tick).

> **Amendment 2 (2026-11-17, written AFTER r7's verdict was closed by the
> frozen tree; governs the control arm only).** r7's own segmenter counters
> falsified the assumed density: realized mean_len = 1020.3 (cuts land at the
> min_len floor essentially always; forced=0), not the spec-expected 1.8–2.0k.
> The literal r7b draw uniform-[1024, 3072] has mean ≈ 2048 = HALF the
> realized r7 density, and then BOTH hypotheses (density-only and
> alignment-only) predict the same r7b outcome (≈ r6, no win) — the control
> would be uninformative. Amended r7b: `segmenter.mode=random` with
> `min_len = max_len = 1024` ⇒ structure-blind FIXED 1024-byte cuts (plus the
> same file-tail clamp), density-matched to r7 within 0.4%. This changes only
> the control; r7's PASS stands exactly as pre-registered. Reading of the
> contrast (after-window definition unchanged, mean of last 5 checks at
> ≥1.0M chars since-fork; r7 realized value 1.9031):
>   - r7b ≤ 1.9231 (r7 level, within +0.02) ⇒ **density-led**: blind short
>     cuts reproduce the win; snap's alignment adds nothing over density —
>     for S3 the mechanism is a step-size knob, alignment component OFF;
>   - r7b ≥ 1.9315 (r6 band or worse) ⇒ **alignment-led**: blind cuts do not
>     reproduce it — snap delta stays ON for S3;
>   - strictly between ⇒ **mixed**: log partial attribution, both annotations
>     carried into the S3 design decision.

## Run protocol (contrast vs r6 base, one variable)

- Fresh fork of frozen `weights_s2f_r6_20261116` into
  `weights_s2g_r7_20261117` (branch guard as in r-series).
- Corpus `data_ext_gated_q625` as-is (no re-render; the delta is in reading,
  not in the gate).
- `train_read_r6.py read data_ext_gated_q625/train --save --weights-dir
  weights_s2g_r7_20261117 --held-out data_ext_gated_q625/val --sample-every
  10 --minutes 280` with `MINAGI_CONFIG=config_s2g.yaml`, `MINAGI_PROBE=1`,
  `PROBE_EVERY=4`, MPS caps as r6, watchdog TERM→KILL TMO=19800,
  completion-watch as r6, rc tee'd to `runs/s2g_r7_mac_*.log` (UTC names).
- Placement: arm-mac relay, `os=darwin`, `max_attempts=1`, walltime 25200,
  priority 20, job `s2g-bytesnap-mac-20261117-r7`. Deadline-only window;
  held-out-governed LR ends runs naturally (r6: 144.4 min of 280).

## PRE-REGISTERED verdict tree (frozen before enqueue)

> **Amendment 2026-11-17, before any training signal (caught by smoke V0).**
> Loading `weights_s2f_r6_20261116` measures `before: 1.9852 ±0.0537` —
> identical to r6's `after:`. The directory is r6's END state (`store.save`
> at the signal-governed stop), not a snapshot at r6's fork point; r6's
> `before: 3.7155` belonged to ITS own base (s0_p1-lineage). Consequences:
> (i) the V0 anchor is 1.9852, not 3.7155 — and V0 doubles as proof of base
> identity; (ii) r6's published curve is fork-relative to a DIFFERENT base,
> so matched-character curve comparison is dropped; the verdict is a pure
> after-window contrast on the same base (the S2f→S2g ladder semantics).
> Rung semantics unchanged: S2g must improve ON TOP of the canonical base.

- **V0 step-0 sanity (fail-fast)**: first held-out "before" within ±0.05 of
  1.9852 (the base's own level; segmenter touches reading, not the val path).
  Outside ⇒ broken wiring, kill, fix, re-enqueue.
- **V1 single-run discipline**: run-local curve is reported fork-relative
  (chars since the 1.9852 state). Resumes: first post-resume point untrusted
  for trend (standing rule); with max_attempts=1 a resume means runner
  double-fire guard — treat as failed-parked, not a curve.
- **V2 verdict — after-window contrast** (S2g after = mean of last 5 checks
  at ≥1.0M chars since-fork, vs r6 after 1.9852 ± 0.0537):
  - below band ⇒ **PASS**: delta #3 stays ON for S3; then r7b random control;
  - band overlap or matched-mean within ±0.02 ⇒ **NEUTRAL**: ON status held,
    r7b random control decides whether structure-alignment or density drives
    any late movement; logged as the verdict, not re-run blind;
  - above band AND matched-mean > 0 ⇒ **FAIL**: delta #3 off for S3; record
    the per-char curve and the spike histogram before any variant.
  Watch-tax caveat: verdicts are per-char, never per-time.
- **V3 throughput (reported, not gating)**: char/s vs r6's 356–384. Mean n
  and cut histogram (snapped vs forced at max_len) reported from the
  segmenter's own counters printed at run end.
- **V4 lane health (OWED from r6, folded in as a runner phase)**: after the
  read phase, one lightweight pass loading the RESULT weights with
  `MINAGI_CONFIG=config_s2g.yaml`: TRAIN-mode forwards over the val slice;
  VISITED vs UNVISITED NLL norm stats + engram top-slot hit share (pattern
  `~/cache/scratch/s2f_impl/smoke_s2f.py`); expert spread via
  `scripts/_s0_expert_spread_20261114.py` windowed by
  `scripts/_s1_split_history_20261114.py` (S2e ref eff_N 31.2→36.8). Any
  V4 anomaly annotates V2; it never gates.
- Overfit-drift watch (r6 signature: held-out bottom 1.9692@100min then
  drift to 2.0152@140 while train fell to 1.41): do not extend the window
  past drift onset; signal-governed stops stand.

## Smoke before enqueue (arm-mac, direct SSH, cheap)

Same-checkpoint arms on a scratch copy (2-file slice, ~100 steps):
(a) OFF arm boot smoke reproduces before-val within ±0.005 of ON arm and the
read path takes the fixed-2048 branch (`seen` deltas all 2048 until tail);
(b) ON arm: segmenter counters show snapped cuts (n<3072 not all equal),
every n ∈ [1024, 3072], no NaN in grads (`wnan=0` via probe), loss curve
falls like OFF; (c) segmenter unit vectors — synthetic NLL sequence with two
planted spikes ⇒ exact expected cut list (module has NO torch dependency,
unit-testable on the pod); (d) `per_char` stash appears only when armed and
equals recomputed CE on a toy batch. Any smoke failure blocks enqueue.

## Mining

Decision points as `exp-s2g-20261117-<n>` via ar_log (cap 8): cut-rule
variant choice (after-spike vs before vs lookahead), z/min/max sizing,
density-confound handling (r7b design), V0/V2 interpretation, continue/abort,
placement. Dated section in `runs/EXPERIMENT_LOG.md` after collection.

## Files

- `~/ir/mini-AGI/minagi/segmenter.py`   — pure snap logic (new)
- `~/ir/mini-AGI/minagi/recur.py`       — per_char stash (flagged)
- `~/ir/mini-AGI/minagi/stream.py`      — FileReader.step(advance=), new_nll
- `~/ir/mini-AGI/train.py`              — read-loop wiring + segmenter counters
- `~/ir/mini-AGI/config_s2g.yaml`       — engram ON + segmenter ON
- `~/ir/s2g_r7_read_20261117.sh`        — runner (fork guard, watchdog, V4 phase)
- `scripts/enqueue_s2g_20261117.py`     — os=darwin raw POST (pod side)
- `data/loop/pending_gpu_step.json`     — collection note for the next tick
