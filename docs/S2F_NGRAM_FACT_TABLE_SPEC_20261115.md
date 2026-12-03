# S2f — unpruned expert-routed n-gram fact table as an Engram-style lookup lane (2026-11-15)

Rung S2 delta #2 of `docs/EXTERNAL_TRAINING_LANES_20261113.md`, specified
spec-first per the `S2A_RECORD_GATE_SPEC_20261114.md` precedent, mirroring the
Engram design points adopted in `docs/RESEARCH_LOG.md` 2026-11-15 item 3
(arXiv:2601.07372: hashed n-gram keys, O(1) retrieval, balance separated from
the expert router, capacity-freeing ablation). Contrast target is the CANONICAL
S2e config (delta #1 ON at q=0.625 keep-high, verdict branch (a) PASS
2026-11-15): S2f = S2e + the fact table, one variable.

## What delta #2 is, made concrete

pt-ai t_583bf0dd framed it as an append-only fact lane whose "routing vector =
write owner AND retrieval key", never pruned while mini-AGI prunes experts,
with the cost quantified as growth vs recall value. Engram shows the tractable
architecture for exactly this on a byte stream: a large lookup table addressed
by hashed local n-grams — O(1), no attention, no softmax over rows — placed
shallow, complementary to MoE conditional computation. S2f implements that
minimal form in our stack; the full "fact-row from decision records" reading
stays on the ladder for after we know the lookup axis helps at all.

### Mechanism (frozen before the run)

At every position t of a forward, from the INPUT token ids only (causal):

```
key_h(t) = poly_hash(tok[t-N+1 .. t], salt_h) mod S     # h = 1..H heads
v(t)     = sum_h  T_h[key_h(t)]                          # H embedding lookups
x(t)    += g * RMSNorm(v(t))                             # gated injection
```

- `N = 3` (Engram's order), `H = 2` heads with different hash salts,
  `S = 32771` slots per head (prime), `d_model = 512`.
- Poly rolling hash `k = (k*N + tok + salt_h) mod S` — only int add/mul/mod,
  portable to MPS (no int64 rotation/bit tricks).
- Prefix padding: positions before the window start use the tokenizer's PAD
  special (implementer reads `minagi/tokenizer.py` and uses the existing pad
  id; recorded as a mined decision).
- `g` = one scalar parameter initialised to EXACTLY 0 ⇒ step-0 forward is
  byte-identical to the S2e baseline model on the same checkpoint. Gradient
  note (pre-registered): at g=0 the tables get zero grad for the first
  optimiser step and start learning the step after; this is gated-injection
  behaviour, not a bug.
- Placement: after the LAST prelude block in `RecurCoder.forward`
  (`minagi/recur.py`, the `for blk in self.prelude` loop), before the
  recurrent core — every row of every character reads the lane
  (Engram's shallow-placement point, our analogue).
- All stream/eval paths go through `RecurCoder.forward` (train reader,
  held-out `stream.Evaluator`, `_measure`) so they see the lane
  automatically. DECODE-TIME single-character extension (ring buffer of the
  last N-1 tokens) is OUT OF SCOPE for S2f: verdicts are held-out-based;
  sampled text is eyeball-only. Declared now, not discovered later.
- Parameters added: 2 x 32771 x 512 = 33.56M = 16.3% of the pool's 205M
  (~11 experts' worth). Chosen so a PASS cannot be dismissed as "free
  parameters" at S3 scale, while MPS memory (67 MB bf16 table) stays trivial.

### The three discipline points, made checkable

1. **UNPRUNED**: there is no eviction path in the module — slots are
   append-only by construction. End-of-run report: slot occupancy (fraction
   of slots with non-zero norm) and a collision sanity check (mean hits/slot,
   most-hitting slot). The expert pool's own prune/grow behaviour is NOT
   touched in S2f (single-delta rule); the pruned-table arm (capped LRU at
   S/4) is S2f-b, run only if S2f PASSes and only to quantify growth-vs-recall.
2. **SEPARATE BALANCE**: the table has NO balance loss — hash addressing has
   no softmax over rows to balance. The main pool's balance term stays at
   1.5e-4 with its vote ledger untouched by the table. Check:
   `pool.balance` contribution in the loss trace is same-magnitude as S2e;
   Engram's "shared routing budget" (freeing MoE experts into the table) is
   explicitly NOT done here — it is the eff_N ablation read-out below.
3. **EFF_N CAPACITY ABLATION (reported, not gating)**: after the run,
   `scripts/_s0_expert_spread_20261114.py` windowed by
   `scripts/_s1_split_history_20261114.py` (same tools as S2a..S2e).
   Engram's capacity claim would show as S2f's eff_N sitting LOWER than
   S2e's (31.2→36.8 over the run) at matched loss — the lane absorbing
   local-structure work that experts otherwise do.

### Feature flag

`config.yaml` gains an `engram:` section (enabled: false, order, heads,
slots) read via the existing `MINAGI_CONFIG` mechanism (like `tools/ab_pool.py`
arms); S2f runs with `MINAGI_CONFIG=config_s2f.yaml`. Default OFF ⇒ every
prior run (S0..S2e) stays reproducible. Checkpoint load of `weights_s0_p1`
into the engram-equipped model is safe by construction:
`store.load` uses `load_state_dict(strict=False)` (new tensors start at their
init) and `_load_optim` skips parameters with no saved moments (fresh Adam
state). Table tensors must be EXCLUDED from Muon (AdamW, like `tok_emb`):
`minagi/muon.py` decides by a non-matrix/embedding predicate — the boot
smoke prints the optimizer routing for the table params and asserts AdamW;
recorded as a mined decision.

## Run protocol (contrast vs S2e, one variable)

- Branch `weights_s2f_20261115` from frozen `weights_s0_p1` (same origin as
  S2e ⇒ S2f vs S2e is single-delta: the table; corpus identical).
- Corpus: reuse `data_ext_gated_q625` as-is — S2e's gate render is verified
  deterministic (kept 23/578/233 byte-identical across S2d-a2/S2e), and S2f
  changes the MODEL, not the corpus, so NO re-render is run.
- `MINAGI_CONFIG=config_s2f.yaml train.py read data_ext_gated_q625/train
  --save --weights-dir weights_s2f_20261115 --held-out
  data_ext_gated_q625/val --sample-every 10 --minutes 60`
- Placement: arm-mac relay (`os=darwin`, raw POST `/v1/jobs`), job id
  `s2f-ngram-mac-20261115`, walltime 25200 s (>= 2x budget), max_attempts=2,
  priority 20. Runner `~/ir/s2f_read_20261115.sh` with the standing guards:
  `[ ! -d weights_s2f_20261115 ]` before the branch copy (resume-safe),
  in-script watchdog TERM→KILL at TMO=12600, rc tee'd into
  `runs/s2f_mac_*.log` (UTC names).

## PRE-REGISTERED verdict tree (frozen before enqueue)

- **V0 step-0 sanity (fail-fast, before any training signal)**: the run's
  first held-out ("before") number must sit within ±0.05 of S2e attempt-1's
  fresh-fork before (3.7155) — with g=0 the models are identical at load, so
  anything outside noise means broken wiring, not a result. On V0 fail: kill,
  no curve is compared, fix + re-enqueue (counts as config choice, mined).
- **V1 single-session discipline**: compare at matched chars 0.3/0.6/0.9/1.3/
  1.6M against S2e's single-session curve (2.9836/2.9488/2.8909/2.8667/2.8688)
  and the after window (2.8663 ± 0.0151 @1.7M). If the job resumed
  (attempt-2): the first post-resume held-out point is UNTRUSTED for trend
  (RESEARCH_LOG 2026-11-15 #1/#2) — stitch with governor annotation.
  First-0.3M NaN in `decode.py multinomial` = retry-expected (S2e attempt-1
  precedent); max_attempts=2 covers it.
- **V2 verdict on the after window vs S2e 2.8663 ± 0.0151**:
  - BELOW band (better) ⇒ **PASS**: delta #2 stays ON for S3; eff_N read-out
    reported alongside; next rung = S2f-b (pruned-table contrast) OR S3 mix
    prep per gate state.
  - Inside band ⇒ **NEUTRAL**: NOT delta-off; next rung = S2f-b with slots×4
    (2^17-ish, ~134M params) to test whether size was the limiter; the
    NEUTRAL verdict itself is the logged outcome.
  - ABOVE band (worse) at matched chars AND no early-window win ⇒ **FAIL**:
    delta #2 goes off for S3; log the per-char curve (if early points won but
    late lost, prefer the hypothesis "table gradient late-stokes the trunk
    gate" and record, don't re-run >1 variant blind).
  - Router-collapse guard on all branches: expert-usage spread shows no
    collapse (same bar as S2a..S2e); a collapse invalidates the comparison
    (implementation interaction), not the delta.
- **V3 throughput**: chars/s reported vs S2e's 466–530; >30% slower is
  flagged and mined, not gating (comparisons are per-char).
- **V4 lane health (reported)**: slot occupancy, top-slot hit share, and a
  spot-check that looked-up slots for repeated strings in val actually fire
  (sanity that the hash is doing what we think).

## Smoke before enqueue (arm-mac, cheap)

2-minute `read` on a 2-file slice, ON vs OFF arms on a copy of the branch:
(a) boot loads weights_s0_p1 with the table tensors listed as "not in the
directory" (expected-missing), AdamW routing asserted; (b) before-val equal
within ±0.005 OFF vs ON; (c) after 100+ steps the ON arm's table grad norm > 0
and its val differs from OFF; (d) val path provably includes the lane (a
hand-set nonzero g changes val at step 0). Any smoke failure blocks enqueue.

## Mining

Decision points logged as `exp-s2f-20261115-<n>` via ar_log (cap 8):
table size/head/order choices, pad-id choice, gate-init reasoning, Muon-exclusion
verification, V0/V2 interpretation, continue/abort, smoke-vs-real divergences.
Dated section appended to `runs/EXPERIMENT_LOG.md` after collection.

## Files

- `~/ir/mini-AGI/minagi/engram.py`      — NgramEngram module (new)
- `~/ir/mini-AGI/minagi/recur.py`       — build + injection after prelude loop
- `~/ir/mini-AGI/minagi/create.py`      — cfg mapping (getattr defaults)
- `~/ir/mini-AGI/config_s2f.yaml`       — engram ON (MINAGI_CONFIG target)
- `~/ir/s2f_read_20261115.sh`           — runner (branch guard, watchdog, rc tee)
- `scripts/enqueue_s2f_20261115.py`     — os=darwin raw POST (pod side)
- `data/loop/pending_gpu_step.json`     — collection note for the next tick
