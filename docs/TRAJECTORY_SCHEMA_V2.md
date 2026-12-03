# Trajectory schema v2 (draft 2026-10-26) — instinct/reasoning fields + provenance

Supersedes v1 (see git-less history below); additive — every v1 field keeps its
meaning, so `import_trajectories.py` and `src/dataset.py` readers tolerate v2 rows.
Rationale: the instinct+reasoning architecture (DESIGN.md) and the shared-stream
continual lane need per-decision confidence, level accounting, explanation
provenance, and reflection linkage — and reflection-poisoning defense (see
REFLECTION_POISONING_20261026.md) requires write-time metadata the v1 schema
cannot express.

## New top-level fields

```json
{
  "v": 2,

  "confidence": 0.71,
  "confidence_src": "d1-head-calib-v0",
  "reasoning_level": "L0",
  "escalated_from": null,

  "explain": true,
  "rationale": "cheapest test, highest expected signal",
  "rationale_src": "reasoner-L3",

  "outcome_pred": {
    "success_p": 0.8,
    "metric_delta_est": 0.15,
    "surprise": 0.18
  },

  "provenance": {
    "generator": "instinct-d1-ft-v3 | reasoner-miniagi-M4 | teacher-qwen3.5-9b",
    "stream_pos": [1841220, 1841912],
    "parent_traj": "traj-2026-10-08-0001",
    "reflection_of": "traj-2026-10-25-0077",
    "superseded_by": null
  },

  "verification": {
    "status": "verified | unverified | disputed",
    "method": "backend-metric | re-run | cross-check-head-vs-gen | judge",
    "verified_at": "2026-10-26T14:02:00Z"
  }
}
```

## Field rules (v2 additions)

- `confidence` ∈ [0,1]: the instinct head's calibrated pick-confidence. REQUIRED on
  every decision row once the B-gate model produces one (rows predating calibration:
  omit, don't fake). This is the router input for `reasoning_level` escalation.
- `reasoning_level` ∈ {L0,L1,L2,L3} (DESIGN.md ladder). `escalated_from` = level of
  the row that triggered this escalation (disagreement/surprise), else null.
  Level accounting is how we audit whether the calibration router is starving or
  drowning the reasoner.
- `explain`: whether a rationale was requested (chat-template param). `rationale`
  is the NL explanation; `rationale_src` names the organ that authored it
  (instinct rows may carry a reasoner-written rationale after L3 reflection).
- `outcome_pred`: the instinct's *prediction* before acting. On outcome backfill,
  `surprise` = normalized |predicted − actual| — the wake signal for the reasoner
  and the training signal for the outcome-prediction head. Filled at backfill time
  alongside `outcome`.
- `provenance.reflection_of`: this row is a reflection born from that traj (bad
  outcome / surprise). `parent_traj` = lineage for candidate proposals.
  `superseded_by`: set when a later verified row retracts this one — soft-delete,
  never edit history in place.
- `verification`: THE poisoning control. Default on any unconfirmed claim is
  `unverified`. Only backend-metric or re-run confirmation grants `verified`;
  `judge` (model-scored, incl. head-vs-gen agreement) tops out at `unverified`
  with `method=cross-check-head-vs-gen` noted. Continual-lane readers (mini-AGI
  stream, n-gram writes, fine-tune set) filter on this — see poisoning doc.
- v1 `score` semantics unchanged; v2 rows may carry `score_src` (string) noting
  who scored, for audit.

## Backfill & compatibility

- Existing JSONL rows stay valid v1 (no `v` key ⇒ v1). `src/schema.py` gains an
  optional-field v2 model; renderer (`render_stream`) serializes v2 fields in a
  stable field order so byte-offset stream_pos stays reproducible.
- `logger.py` writes `v: 2` on new rows; `explain/confidence` omitted when unset
  (absent ≠ zero).
- Migration script one-time: set `verification.status=verified` on rows with a
  backfilled `outcome.ran=true` (the loop already confirmed those via backend
  metrics), `unverified` otherwise.
