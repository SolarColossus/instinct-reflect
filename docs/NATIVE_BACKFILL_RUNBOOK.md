# Native-Backfill Runbook v1 (spec: data/loop/native_backfill_v1.json)

Goal: recover additional NATIVE decision trajectories (schema V2) from historical
loop-tick transcripts. These count toward the freeze-until-1000 native gate, so
QUALITY beats yield — a rejected candidate costs nothing, a wrong one pollutes
the decision-model training set. Expected honest yield: 150–400 rows. NEVER pad.

## Inputs
- Historical tick transcripts: `runs/loop_ticks/*.log` (authoritative; they contain
  the decision narrative, tool results with rc, and the end-of-tick report).
  Process oldest→newest; include every .log ≥ 4 KB (smaller = held/silent ticks).
- Already-native rows: `data/trajectories/trajectories-*.jsonl` — the headline
  trajectory of each tick is already logged; do NOT duplicate it.
- Prior art to reuse: `scripts/import_session_traces_20261111p3.py` (resumable
  importer pattern, (session,anchor) dedupe), `_chk_session_pass3_20261111.py`
  (checklist pattern).

## What counts as a recoverable decision
A decision point in the transcript with ALL of:
1. **A real fork** — the transcript shows ≥2 viable actions considered or forced
   by an observed event (error rc, gate state, missing file, API drop, GPU-contention
   choice, harvest-vs-log-vs-launch). Alternatives must be RECONSTRUCTED FROM THE
   LOG ONLY — never invent alternatives the session never faced.
2. **An observable outcome** — later lines in the same transcript (or the tick
   report) prove the result: rc values, corpus/gate count deltas, test counts,
   artifacts produced, "backfill only — finished work" confirmations. If the
   outcome cannot be quoted, SKIP the candidate.
3. **Decision-relevance** — exclude pure mechanics (ls/cat/grep with no branch,
   file writes, logging boilerplate). If choosing differently would not have
   changed tick behavior materially, SKIP.

## Row construction (TRAJECTORY_SCHEMA_V2)
- id: `native-backfill-<tickdate>-<sessionid>-<NN>` (NN per-session counter)
- task: tick identity + decision point summary (one line)
- context: gate/corpus/GPU/user-activity state at the decision, quoted-compact
- candidates: the logged alternatives only, ids short, action = what would have happened
- choice: the one taken; reason: the transcript's rationale (quote or compress,
  no embellishment)
- outcome: {ran, success, metric_delta (only if the transcript quantifies it,
  else 0.0), notes: MUST include a direct evidence quote + source loc}
- verification: status=verified, method="backfill-transcript-evidence" ONLY if
  outcome is proven by rc/counters/report lines; otherwise SKIP (no sentiment,
  no unverified native rows)
- score: graded strictly per docs/PHASE_B_GATE_SPEC.md grader standards —
  same bar as live loop ticks. Score <0.5 rows: log them (they are valid
  negative examples) but list them in the run report.
- provenance: {generator: "loop-tick-backfill", external: false,
  parent_traj: <headline traj id of that tick if findable>,
  source_data: "runs/loop_ticks/<file>#L<line>-L<line>"}
- ts: the ORIGINAL decision time (from transcript), not backfill time.
- Per-session cap: 8 recovered decisions (same cap as live ticks). Prefer the
  highest-consequence ones.

## Landing
- Append per-day files `data/trajectories/trajectories-YYYY-MM-DD.jsonl` matched
  to the ORIGINAL ts date. Update `data/corpus_gated_*.jsonl` export after.
- Idempotency: re-running must skip ids already present. Write a resumable
  progress file `data/loop/native_backfill_state.json`
  ({processed_logs: [...], rows_written: N, skipped: {reason: count}}).
- Log ONE meta-trajectory for the backfill run itself (normal ar_log path,
  generator loop-tick), summarizing yield + skip-reason histogram.

## QC gate (mandatory before declaring done)
Write `scripts/_chk_native_backfill_v1.py` asserting, across all touched files:
- schema completeness + score ∈ [0,1]; rollups in bounds
- ids unique; zero collision with existing native rows and with each other
- every row's notes contain an evidence quote ≥20 chars + resolvable source_data loc
- generator=="loop-tick-backfill" ⇒ external==False; no status==sentiment anywhere
- per-session count ≤8; ts ≤ provenance log mtime (no time travel)
- candidates length ≥2 for every row
Then report: rows written, skip histogram (no-fork / no-outcome / mechanic /
duplicate), score distribution, checklist output. Spot-check: print 5 random
rows with their evidence lines for the operator.

## Completion protocol
When done + QC green: delete `data/loop/native_backfill_v1.json`, remove the
ACTIVE-TICK BACKFILL TASK sentence from data/loop/loop.json prompt, commit, and
end the tick report with native scored X/1000.

## 2026-11-19 — Dedicated backfill lane (throughput A+B+C, quality unchanged)

Accrual was 1 pass/tick (~5/day) because backfill rode the IR/SP alternation.
Added a **dedicated hourly lane** outside the turn token:

- Cron `ir-backfill-lane` (d6523a0ccba3, no-agent, hourly) →
  `~/scripts/ar_backfill_tick.sh` →
  `scripts/ar_backfill_ctl.sh tick`. Engage/disengage:
  `ar_backfill_ctl.sh on|off` (flag `data/loop/backfill_lane.json`).
  Lane sessions log to `runs/backfill_ticks/`.
- Gates: enabled-flag → flock (one lane session at a time) → user-activity
  gate → gufo settle check. No turn token, no gap, no GPU steps ever.
- Batching: a session takes the screener's top N logs
  (`BF_LANE_MAX_LOGS`, default **3**; raise toward 5 only after green QC has
  seen lane rows), session cap stays **8 rows**. Batching changes HOW MANY
  logs a session takes, never HOW each log is mined: full read, verbatim
  quotable arms (CRLF-normalized), negative checks, live-row checks,
  honest-zero ingest with skip notes, quote-checker ALL_OK BEFORE ingest.
- Queue ordering (screener `scripts/_bf_queue_screener_20261119.py`) is
  ORDERING ONLY — never admission relaxation. Freshness window skips logs
  newer than `BF_LANE_WINDOW_DAYS` (2): since the 2026-11-13 multi-decision
  directive fresh logs are already live-covered, and their embedded brief
  recites precedent-chain vocabulary and inflates marker scores.
- Concurrency contract with the IR tick: `ingest` re-checks `processed_logs`
  and row ids are deterministic (`native-backfill-<date>-<stem>-NN` +
  duplicate-id skip), so lane-vs-tick races waste at most one mining pass —
  never double-write, never unverify. The lane NEVER rewrites
  `pending_gpu_step.json` (tick owns it), never touches the experiment lane,
  daily research marker, or GPU/hibernate.
- Visibility: lane summaries are cron-delivery `local` (hourly chat spam
  avoided); progress surfaces via the tick's pt-ai card mirrors, the weekly
  corpus-watch, and `ar_backfill_ctl.sh status`.

ERA RULE (from lane smoke 2026-11-19, meta traj-20261119bf56-58): logs on or
after 2026-11-13 are demoted queue-tail by the screener -- their ticks
already mined forks live; they yield only if the tick DIED before mining
(dead tick / API death / mechanics-blocked). Sessions mine pre-directive
logs first (2026-11-02 .. 2026-11-12 is the real-yield band, ~68 logs).
