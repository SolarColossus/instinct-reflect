# RUN PLACEMENT — no test runs on the main pod (user directive 2026-11-22)

Canonical policy for BOTH background loops (instinct-reflect / auto-research and
the Stellar Prophecy engine tick) and for any ad-hoc agent work.

## The rule

**No build, test, benchmark, training or eval run executes on the main Hermes
pod.** The pod is the tick's brain only: git, kanban, `ar_log`/corpus
bookkeeping, gate arithmetic, file I/O, web research. Everything that compiles
or executes the code under test runs on another machine, chosen by the fleet
order below, within the idle guidelines.

If no target is free, **hold the run** (write the pending-state file, report
"HOLD", end the tick clean) — do not fall back to the pod.

Single exception: a measurement whose *subject* is the Strix Halo hardware
(gfx1151/ROCm/iGPU behaviour, gufo itself, NPU) must run on the Halo, because
that is the device under test. Log it as a decision row and keep it short.

## Fleet order + idle guidelines

| target | how to reach | use for | idle rules |
|---|---|---|---|
| **arm-mac** (darwin/arm64) | relay lane `~/relay-app` (os:darwin); direct SSH `arthur@arm-mini.local` for interactive gate decisions | torch/mini-AGI training and eval (the IR S-ladder), anything > ~1 h | idle >90% of the time; multi-hour batches go through the relay so the idle gate applies; a minutes-long smoke over direct SSH is not preemption |
| **the gaming PC** (Windows, RX 7900 XT) | relay (https://ai.the cluster/relay) | REAL-GPU rungs for SP (gameplay, real-hardware perf A/B), short CUDA/DML runs | the user's machine: the relay idle gate (`active==0 AND idle_secs>=120`) is the contract, queued jobs simply wait; NEVER `OFFLOAD_IGNORE_ACTIVITY`; `idle_exempt:true` only when the user is actively waiting at that box; short runs only |
| **cpu-worker** (Ubuntu 26.04 k8s worker, 12 cores, 30 GB, RX 5xx, system mesa) | direct SSH `hermes@cpu-worker.local`; SP runner at `~/sp-runner` | **default off-pod runner**: SP build/unit tests/gate bench/headless renders/shadow-probe via `mars-brutal/tools/b2/offpod_b2.sh`; CPU-heavy python lanes | shared cluster node, not relay-attached → self-gate: the runner refuses when `loadavg > 0.9×cores` (exit 75 → HOLD and retry next tick), runs `nice -n 10` on ≤8 cores (`CPU_BUDGET`), stays on lavapipe so the node's GPU is left to cluster workloads, one run at a time |
| main pod (this box) | — | orchestration only | no test runs (this directive) |

Never preempt a machine with an active user. The user's activity always wins:
wait, hold, or pick another target.

## Verified state (2026-11-22, measured on the actual boxes)

- SP lane on cpu-worker: `495 passed, 0 failed`; standard gate bench
  `[perf] frames=1216/1212/1283/1261` (lavapipe, 8-core cap, 320x180/8 s/shadow
  site); `--shadow-probe` at the bench site reproduces the pod-anchored oracle
  exactly (`rays=9801 occluded=7807 (79.66%)` vs the recorded 79.7%).
- cpu-worker: dotnet SDK 10.0.403 at `~/.dotnet` (pod-parity version), lavapipe
  ICD present (`/usr/share/vulkan/icd.d/lvp_icd.json`), repo + MOLA tiles under
  `~/sp-runner`, Xvfb from the pod-extracted debs. Setup details and the two
  non-obvious blockers (unversioned `libvulkan.so`, `XKBCOMP_REAL`) are in
  `mars-brutal/tools/b2/env_b2.sh` and `mars-brutal/docs/offpod-runner-b2-20261122.md`.
- arm-mac and the gaming PC relays both online and idle at the time of writing
  (`idle_samples`: arm-mac 3600 s / the gaming PC 23235 s, `active=0`).

## Perf-series consequence (SP)

Gate numbers are machine-specific. The pod series (baseline 3513 frames, seeded
`c837d3d` era) is ARCHIVED as of 2026-11-22; the gate was re-anchored on
cpu-worker. Never compare across machines, and give any other runner (the gaming PC
real-GPU included) its own baseline file.
