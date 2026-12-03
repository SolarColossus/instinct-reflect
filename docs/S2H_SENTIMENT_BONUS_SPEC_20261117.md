# S2h — sentiment-bonus loss weighting over sentiment-graded records (2026-11-17)

Rung S2 delta #4 of `docs/EXTERNAL_TRAINING_LANES_20261113.md`, spec-first per
the S2A/S2F/S2G precedent. Contrast base is the CANONICAL
`weights_s2f_r6_20261116` (same lineage used by r7/r7b; measured `before:`
1.9852 ± 0.0537 — V0 doubles as base-identity proof). One variable: the
per-character weight of the learning loss. Model, corpus bytes, optimizer,
gate config, probes, caps and the fixed-2048 advance are inherited from r6
unchanged (segmenter OFF in this arm).

## Fuel (live census this tick, 2026-11-17)

- Pool: 75 external rows `verification.status=sentiment` (score 0.6 implicit
  acceptance ×71, 0.5 ×4 — all POSITIVE-side; correction rows never carry the
  sentiment status). Subject: hermes_sessions only.
- Rendered into the gated q625 corpus (render embeds
  `verification: <status> <method>` + `score:` per record): **44 sentiment
  records in train** (20 files, subject hermes_sessions), 2 in val. The
  experiment acts on the 44 train records; the pool/val delta is reported,
  not acted on.

## Mechanism, concrete against the real read path

The `read` trainer (`FileReader.step`, stream.py) re-forwards the whole
window ending at the cursor and learns all of it; the ponder-weighted CE is
reduced `L.sum(0).mean()` (recur.py). S2h replaces the flat mean with a
**weighted mean**: `loss = (L.sum(0) * w).sum() / w.clamp_min(eps).sum()`.

- `w ∈ {1, 1+bonus}` per character stream position; bonus = **0.50** frozen
  (2-channel rule keeps sentiment rows second-class; 1.5x on ~2% of chars is
  bounded by construction, RESEARCH_LOG 2026-11-13 item: "keep sentiment
  bonus bounded"; alternatives rejected: score-derived w = 1+2·(score−0.5)
  (score is 0.5/0.6 quantized — same result, less auditable), 2.0x (exceeds
  the bounded-influence line for a second-channel grade), per-field weighting
  of `chosen:` only (needs field-boundary sidecar; whole-record is the
  simplest faithful shape and task/context text is cheap to learn anyway)).
- The weight map is a **sidecar companion** file: `<txt>.sw`, uint8 length
  == `as_stream(txt)` length, 1 at positions inside a sentiment-positive
  record else 0. Built OFFLINE (`s2h_build_weights_20261117.py`) from the
  corpus bytes alone: records split on line-initial `task:`; a record is
  sentiment-positive iff its span contains the exact line-prefix marker
  `verification: sentiment`; the span mapping counts ids exactly like
  ByteTokenizer (specials 1 id, else len(utf-8 bytes)). Builder validates
  every sidecar against `as_stream` length and prints a share report
  (`S2H_BUILD_JSON`).
- Wiring: `FileReader` loads the companion only when config
  `sentiment_bonus.enabled` is true and a `.sw` sibling exists for the opened
  file (`r.sent_w`, torch float32 on device, built once per open);
  `FileReader.step` passes `weights=r.sent_w[start+1:end+1]` to
  `model(...)`; `RecurCoder.forward(..., weights=None)` applies the weighted
  reduction shown above only when weights is not None. `weights=None` keeps
  the prior path bit-identical (unit-proved: w≡1 weighted == unweighted).
- The held-out `before:`/checks run unweighted (eval path never passes
  weights) — the verdict metric's definition is untouched by the delta.
- Config `config_s2h.yaml` = r6 base + `sentiment_bonus: {enabled: true,
  bonus: 0.5}`; default OFF keeps every prior invocation byte-identical.

Declared confound: a reweight raises total gradient scale by ≈ bonus ×
sentiment char share (builder reports the share; expect low single-digit %).
The held-out-governed LR absorbs scale; a PASS is still ambiguous between
"sentiment targeting" and "slightly more gradient". The structure-blind
CONTROL arm r8b (same bonus mass on a matched-random set of NON-sentiment
records, sidecar rebuilt with mode=random) rides only if r8 is PASS/NEUTRAL
(one rung per tick), per the r7→r7b precedent.

## Run protocol (contrast vs r6 base, one variable)

- Fresh fork of frozen `weights_s2f_r6_20261116` into
  `weights_s2h_r8_20261117` (exists-guard exit 10).
- Corpus `data_ext_gated_q625` bytes as-is; sidecars added next to the 44
  affected-file set (every train file gets one; 0-share files are valid).
- `train_read_r6.py read data_ext_gated_q625/train --save --weights-dir
  weights_s2h_r8_20261117 --held-out data_ext_gated_q625/val --sample-every
  10 --minutes 280` with `MINAGI_CONFIG=config_s2h.yaml`, `MINAGI_PROBE=1`,
  `PROBE_EVERY=4`, MPS caps as r6, watchdog TERM→KILL TMO=19800,
  completion-watch as r6, rc tee'd to `runs/s2h_r8_mac_*.log` (UTC names).
- Placement: arm-mac relay, `os=darwin`, `max_attempts=1`, walltime 25200,
  priority 20, job `s2h-sentbonus-mac-20261117-r8`.

## PRE-REGISTERED verdict tree (frozen before enqueue)

- **V0 step-0 sanity (fail-fast)**: first held-out `before:` within ±0.05 of
  1.9852 (weights never touch the val path; outside ⇒ broken wiring, kill,
  fix, re-enqueue).
- **V1 single-run discipline**: max_attempts=1; a resume means runner
  double-fire guard — treat as failed-parked, not a curve.
- **V2 verdict — after-window contrast** (same definition as r7/r7b: mean of
  last 5 held-out checks at ≥1.0M chars since-fork; reference base after
  1.9852 ± 0.0537, lineage decisive lines):
  - ≤ 1.9231 ⇒ **PASS**: delta #4 ON for S3; enqueue r8b control;
  - strictly between 1.9231 and 1.9315 ⇒ **NEUTRAL**: ON status held, log as
    the verdict; r8b control decides the scale-vs-targeting question;
  - ≥ 1.9315 ⇒ **FAIL**: delta #4 OFF for S3; before any variant, record the
    train-loss curve and the sentiment-span per-char deltas.
- **V3 reweight share (reported, not gating)**: sentiment char share of the
  train corpus from the builder report; expected gradient-scale lift
  bonus×share stated next to V2 so the reader can discount it.
- **V4 lane health (reported only)**: same folded runner phase as r7/r7b
  (`v4_lane_health.py weights_s2h_r8_20261117 40` under config_s2h).

## Smoke before enqueue (arm-mac, direct SSH, two-arm boot on scratch copies)

(a) OFF arm (config.yaml, sidecars present) boots clean — no `[s2h]` line,
probe wnan=0 err=0, `before:` ≈ 1.9852; (b) ON arm prints
`[s2h] sentiment weighting ON: bonus=0.5 files_loaded=…`, `before:` within
±0.005 of the OFF arm, short-window train loss falls like OFF, no NaN;
(c) builder validation green on all train files (length == as_stream), unit
vectors on synthetic text pass on the pod (module has no torch). Any smoke
failure blocks enqueue.

## Mining

Decision points as `exp-s2h-20261117-<n>` via ar_log (cap 8): weight-profile
choice, sidecar-vs-render-embedding choice, marker-matching rule, V0/V2
interpretation, continue/abort, placement, control design. Dated section in
`runs/EXPERIMENT_LOG.md` after collection.

## Files

- `minagi/sentbonus.py`            — pure builder logic (new, no torch)
- `s2h_build_weights_20261117.py`  — sidecar builder + share report (pod-side script, run on mini)
- `minagi/recur.py`                — weighted reduction (flagged, weights=None default)
- `minagi/stream.py`               — FileReader companion load + step weights
- `train.py`                       — sentiment_bonus config wiring + boot line
- `config_s2h.yaml`                — r6 base + sentiment_bonus ON
- `~/ir/s2h_r8_read_20261117.sh`   — runner (fork guard, watchdog, V4 phase)
- `scripts/enqueue_s2h_20261117.py`— os=darwin raw POST (pod side)
- `data/loop/pending_gpu_step.json`— collection note for the next tick
