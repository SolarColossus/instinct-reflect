# External-corpus training lanes — directive + ladder (2026-11-13)

## User directive (2026-11-13)
Start running **training experiments with the external corpus** in the IR loop.
Mine those experiments to grow the **native** corpus. Start with the **known
Mini-AGI recipe** (volotat/mini-AGI) for sanity checks, then add **our
architecture changes incrementally**. Once the native corpus has grown enough
through the architecture build-out, **mix it in as the dominant source** for
real training runs. During experimentation the smaller native trace set is
used to *test the architecture and shape desired behavior*, not as the
training fuel.

### Freeze semantics (this directive)
- `freeze-until-1k` (traj-20261107-ebe5ec) still governs the **native gated
  decision-model full training** (Phase-B "real run" on the curated corpus).
- **External-corpus experiment runs on this ladder are explicitly user-approved
  GPU work** — they do NOT violate the freeze. The 1k counter stays pure:
  external rows never enter `data/trajectories/`; experiment-mined decision
  rows DO (they are loop-native).

## Reference recipe facts (volotat/mini-AGI, README snapshot 2026-11-13)
Full snapshot: `docs/reference/MINAGI_README_20261113.md`. Distilled:
- Byte-level: vocab 265 (256 bytes + 9 structural markers), context 4,096.
- MoE expert pool that **grows and prunes itself during training**; new experts
  by **recombination** of hidden units + routing-bias trial lift; Switch-style
  balance term (default weight 0.003).
- **Halting head** (adaptive depth, PonderNet recipe inside training).
- Optimizer: Muon-style **orthogonalised momentum**; moments belong to the
  expert, not the VRAM slot.
- **Trunk LR = 0.1× experts LR** — the anti-forgetting mechanism (PG19 cold
  switch test: forgetting +1.27 nats → +0.13 nats).
- **No LR schedule**: a controller nudles LR per held-out eval (ease ~0.2%/eval
  on plateau, up ≤0.08%/eval, ×2 on confirmed domain jump). Continual example
  cmd uses `--lr 2.08e-4`.
- Held-out protocol: fixed whole 4,096-char blocks from `data/val`, 8 blocks
  per subject per check; published trajectory at ~4.36B chars read: held-out
  0.5630 nats (0.8122 bits/char); own data-scaling law α≈0.175.
- Trains on a single 8 GB-VRAM GPU → fits the Halo iGPU with headroom.

## The ladder (one rung per tick where possible; one variable per experiment)

### S0 — Baseline sanity: reproduce the known recipe
- Vendor the repo under `vendor/mini-AGI` (pinned commit, in README note).
- Build corpus via its `python3 -m corpora all`; run its published continual
  recipe for a short bounded run — PLACEMENT: relay-first per the
  Heavy-step placement section (arm-mac preferred; runners must be
  OS-portable torch, device auto-probe). Local ROCm stack
  (`llm-train-rocm715` / venv-rocm70 lane via gufo_hibernate.sh) only as the
  gfx1151-specific confirmation pass after the relay sanity run.
- PASS = held-out loss decreases with the same fixed-block protocol and no NaN
  / router collapse; log to `runs/decision_lane_status.txt`.

### S1 — External corpus as reading lanes
- Render `data/trajectories_external/*.jsonl` (2,455 rows as of 2026-11-13:
  agentinstruct, swe-agent shards ×5, session traces) into byte-stream subject
  folders (`task/context/candidates/chosen/outcome` per record; one folder per
  source = one subject so the lane-share controller sees them separately).
- PASS = stable decreasing loss + expert usage stays spread (no collapse to a
  few experts on trajectory text).

### S2 — Our architecture deltas, one at a time (contrast vs S1)
1. **Decision-stream record gate** (pt-ai t_14cd0599 pattern): decision module
   consequence/routing signal decides *what is fact-worthy* at record time —
   single forward pass, no generative critic.
2. **Unpruned expert-routed n-gram fact table** (pt-ai t_583bf0dd): append-only
   fact lane; routing vector = write owner AND retrieval key; mini-AGI prunes
   experts — the fact table never prunes; cost quantified = growth vs recall
   value.
3. **Byte-lane trajectory shaping**: boundary-concentrated uncertainty as free
   segmentation for record chunking (RESEARCH_LOG adopt, byte-lane note).
4. **Sentiment bonus** shaping once enough sentiment-graded rows exist.
- Each delta = its own run vs the S1 contrast at equal chars; record effect on
  held-out + cross-subject recall after a subject switch.

### S3 — Native becomes dominant
- Trigger: native ≥ ~500 scored rows AND backfill lane (`native_backfill_v1`)
  complete + QC green. Mix native:external ≥ 2:1 for real runs (remix policy:
  docs/REFLECTION_POISONING_20261026.md); keep external as grounding remix,
  never the majority.

## Mining rule (applies to EVERY experiment on this ladder)
- Log every real decision point of the experiment (config choice, loss/rc
  interpretation, continue/abort, contrast verdict) via `ar_log log+outcome` —
  lane-A rules: real alternatives, quotable evidence-backed outcome, cap 8/run,
  ids `exp-<stage>-<date>-<n>`, `external=false`. These count toward 1k.
- After each run append a dated section to `runs/EXPERIMENT_LOG.md`: stage,
  config, chars read, loss curve summary, verdict, next rung.

## Heavy-step placement (user directive 2026-11-13: RELAYS FIRST; 2026-11-22: the main pod is out)
**No run on this ladder may execute on the main Hermes pod** (it hosts gufo and
is now the tick's brain only). Fleet policy + idle rules:
`docs/RUN_PLACEMENT_20261122.md`.
Priority order for every heavy training step on this ladder:
1. **arm-mac** — first choice for experiment runs (mini-AGI fits its resources
   comfortably; it is idle >90% of the time). Relay lane `~/relay-app`
   (SSH arthur@arm-mini.local as fallback path).
2. **the gaming PC** — second choice, spare cycles only. It is the user's gaming
   machine: respect that the user may need it. Rely on the relay agent's
   activity gate (never `OFFLOAD_IGNORE_ACTIVITY` for these jobs), prefer
   short runs there, and keep arm-mac for anything > ~1 h.
3. **cpu-worker** (`ssh hermes@cpu-worker.local`) — shared k8s worker, 12 cores /
   30 GB, python3.14 + docker + lavapipe; good for CPU-heavy lanes (it has **no
   torch** installed — probe before planning a torch lane). Self-gate: check
   `loadavg <= 0.9×cores` first, run `nice`d on ≤8 cores, one run at a time, and
   leave the node's GPU to cluster workloads. Never modify existing k8s
   resources from a tick.
4. **Local iGPU via `gufo_hibernate.sh`** — only when the step's *subject* is
   the Halo hardware itself (gfx1151/ROCm/iGPU or gufo behaviour). Since
   2026-11-22 this is no longer a convenience fallback: if the relays and
   cpu-worker are all busy, HOLD (pending-state file + clean report) instead of
   running on the pod.
- Relay mechanics (gpu-offload relay, see device-relay-ops skill): upload
  artifact blob BEFORE enqueue (sha-addressed), build the auth header at
  runtime from tools/relay_token.py, never transcribe masked tokens.
- **Queue has no OS targeting** (known TODO on t_a3b51e9f): any live relay
  claims any job → keep experiment runners OS-portable (python + torch;
  device selection `cuda`/`mps`/`cpu` by probe), or enqueue when only the
  intended relay is online. Check relay liveness before choosing the lane.
- User-availability rule: if a run would occupy a device through likely
  interactive hours and the user hasn't said otherwise, prefer arm-mac; if
  both relays are active with user work, queue and let the activity gate
  release the job when idle — do NOT preempt the user.
- Collection stays the same: write `data/loop/pending_gpu_step.json`
  (lane + job id + log path) after enqueue; collect on the next tick; never
  wait in-session. Watch pod RSS (12 GiB limit) for the local fallback case.
