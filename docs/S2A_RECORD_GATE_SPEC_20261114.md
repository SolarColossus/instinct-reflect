# S2a — decision-stream record gate as a COUNTERFACTUAL-SHIFT gate (2026-11-14)

Rung S2 delta #1 of `docs/EXTERNAL_TRAINING_LANES_20261113.md`, specified per
`docs/RESEARCH_LOG.md` 2026-11-14 item 1 (adopt): the record gate must be an
A/B replay test — *does the reflection text change the model's prediction of
the decision* — not a consequence-score heuristic. (This file re-drafts the
spec after the 2026-11-14 05:54 tick announced it but died on a
KeyboardInterrupt before writing it.)

## Mechanism

One decision record (S1 render shape) splits into:

- `base`      = task / context / candidates sections
- `target`    = the `chosen:` line (the decision)
- `reflection`= the post-decision sections (`outcome:` / `verification:` /
  `score:`) — what the loop claims is "fact-worthy" material

Gate score for a record, computed with the CURRENT model (frozen
`weights_s0_p1`, no training in the scoring phase):

```
shift = NLL(target | base) − NLL(target | base + reflection)
gate  = |shift| / len(target)          # nats-per-char, record-length-free
```

`NLL` is the sum of per-character next-byte NLL over the target span, each
variant streamed from a fresh attention cache (same forward path as
`minagi.stream.Evaluator`, no_grad, no padding). Both variants are causal:
the reflection is placed BEFORE the chosen line in variant B, so the replay
asks "given this reflection, how predictable is what the agent actually did?"

**Keep rule (frozen before the run, one knob only):** a record with a
reflection keeps it iff `gate ≥ median(gate)` over that subject's scored
train records. Records without a reflection pass through untouched. Failing
records keep their `base + target` with the reflection section STRIPPED —
the delta changes record CONTENT, not the visit schedule or char budget.

Rationale for median split (vs a hand-picked ε): it is self-calibrating per
subject (the three corpora have very different reflection verbosity), it
fixes the kept-fraction at 50% so the contrast with S1 cannot be explained
by "more/g less text overall", and it needs no tuned constant we could be
accused of fitting. The shift DISTRIBUTION itself is saved (`GATE_META.json`)
and is a result of the experiment, not an input to it.

## Run protocol (contrast vs S1, one variable)

- Branch `weights_s2a_20261114` from the frozen `weights_s0_p1` (same origin
  as S1 → S2a vs S1 is a single-delta comparison).
- Train lanes: re-render of the SAME records with the gate applied
  (`data_ext_gated/train/<subject>`), identical group-aware split, identical
  24 KB packing (reuses `scripts/render_s1_external_20261114.py` functions so
  the record set and file shapes match S1 byte-for-byte where the gate says
  keep).
- Held-out: **byte-identical copy of S1's `data_ext/val`** — the curves are
  directly comparable, no re-split.
- `train.py read data_ext_gated/train --minutes 60 --held-out
  data_ext_gated/val --sample-every 10` — same budget/rate as S1; report
  loss-vs-chars curves and compare at matched chars (S1 read 0.70M chars in
  60 min at ~195 char/s).
- Runner = the S1 defect fixes: in-script watchdog (TERM→KILL, no GNU
  timeout on macOS), job walltime ≥ 2× training budget, rc tee'd into the run
  log. NEW guard for the scoring phase: `--deadline` (launch + 90 min);
  unscored records at the deadline default to keep, so a slow scorer degrades
  to "more S1-like", never to a failed job.
- Placement: arm-mac relay (`os=darwin`, raw POST `/v1/jobs`), idle device;
  the gaming PC untouched (spare-cycles rule). Scoring ≈ 2 forwards × ~2.5 KB/record
  over 2,455 records ≈ 12 MB of batched-1 forwards — expected well inside the
  90-min deadline; measured and logged either way.

## PASS / FAIL bar (same shape-only scope as S0/S1)

- PASS-S2a(gate) = held-out on the shared val decreases at least as far
  **per char read** as S1's curve at matched chars, and the expert-usage
  spread script (`scripts/_s0_expert_spread_20261114.py`, after windowing
  with `scripts/_s1_split_history_20261114.py`) shows no router collapse.
- Secondary read-outs (reported, not gating): per-subject held-out deltas vs
  S1, kept-vs-stripped shift distribution, chars saved by stripping.
- Shape-only: ~0.7M chars here vs the reference run's 4,578M — verdicts
  describe direction on this scale, nothing more.

## Mining

Every real decision point (ε-rule choice, deadline handling, loss-curve
interpretation, continue/abort) logged as native trajectories
`exp-s2a-20261114-<n>` via ar_log (cap 8), plus a dated
`runs/EXPERIMENT_LOG.md` section after collection.

## Files

- `scripts/render_s1_external_20261114.py` — reused record renderer (scp'd)
- `scripts/s2a_gate_render_20261114.py`    — scorer + gated re-renderer (runs on relay)
- `scripts/s2a_read_20261114.sh`           — arm-mac runner (3 phases, watchdog, rc tee)
- `scripts/enqueue_s2a_20261114.py`        — os=darwin raw POST
- `data/loop/pending_gpu_step.json`        — collection note for the next tick
