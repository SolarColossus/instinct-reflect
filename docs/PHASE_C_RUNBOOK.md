# Phase C — Qwen→mini-AGI transplant runbook

Rebased onto upstream `8f74c58` (2026-10-24) on 2026-10-23: vendored copy is
now at origin/main. Relevant upstream changes since our `5c57a38` pin: per-expert
LRs (`--newborn-lr`), held-out-governed LR controller (`minagi/governor.py`,
`plasticity.py` rewrite — no schedule anymore), lane scheduling
(`minagi/lanes.py`, `--lane-weights`), `create.py` moved into the package, and
`train.py read` auto-creates the weights dir if missing.

## Where it runs
`calibrate` needs torch+transformers → IN-POD: `source scripts/rocm_torch_env.sh`
(torch 2.10.0+rocm7.0 in `~/venvs/venv-rocm70`; GPU works with gufo
active since 2026-10-24). `fit` and `apply` are numpy-only (verified here in a
`uv` venv). Teacher: `Qwen/Qwen3.5-9B` (fits the Halo's unified memory).

## Commands
```bash
# 1. teacher states over the trajectory lane + a general slice
python src/transplant.py calibrate --teacher Qwen/Qwen3.5-9B \
  --corpus data/exports/lane.bin --out runs/transplant/calib

# 2. projections + donor selection (numpy; runs anywhere)
python src/transplant.py fit --calib runs/transplant/calib \
  --out runs/transplant/fit
# -> fit_report.json: per-layer variance_kept + sim_to_others, donors

# 3. create a fresh mini-AGI, then write provenance/init into it
#    (upstream >= aa9d53f: create is a package function; train.py also
#    auto-creates a missing weights dir on first read)
cd vendor/mini-AGI && python -c "from minagi.create import create; \
  create('./runs/minagi-v0')"
python src/transplant.py apply --fit runs/transplant/fit \
  --weights runs/minagi-v0

# 4. bootstrap: freeze trunk, train on the trajectory lane, then unfreeze
#    at 0.1x — upstream exposes this directly: train.py read --trunk-lr-mult 0
#    (frozen) then --trunk-lr-mult 0.1 (mini-AGI's continual constant, also
#    config.yaml training.trunk_lr_mult). Keep --newborn-lr on (default since
#    574a397) so pool experts seeded from teacher MLPs become useful.
python train.py read data/train --save --weights-dir runs/minagi-v0 \
  --trunk-lr-mult 0 --held-out data/val
```

## Verified
- `fit` end-to-end on a synthetic 33-layer x 4096-d teacher-state file:
  donors = prelude [0,1], recurrent 16; report + projections.npz written.
- 2026-10-25: REAL fit completed on (33,8192,4096) teacher states
  (`runs/transplant/fit`: donors prelude=[0,1], recurrent=13; variance_kept
  0.79–0.91 across 33 layers). `apply` vs NEW-upstream `create` roundtrip
  VERIFIED: fresh `runs/minagi-v0` (64 experts x 3.1M params, d_model 512)
  + provenance.transplant written (`scripts/run_apply_roundtrip_20261025.sh`).
  Caveat found: `minagi/create.py` imports torch — run `create` in
  venv-rocm70; `fit`/`apply` stay venv-numpy.
- `apply` writes provenance into the weights manifest atomically.
- 2026-10-29: re-fit on FRESH calib (2026-10-28 corpus refresh) donors =
  prelude [0,1], recurrent **8** (was 13); variance_kept 0.781–0.902. First
  relaunch OOM'd in-pod (35GB float64 CKA concats) — fixed in `cmd_fit` with a
  global 512-row subsample + shared gram math (peak <10GB). Provenance
  re-applied to `runs/minagi-v0` rc=0 (`runs/apply_20261029_071732.log`).
  Donors are corpus-sensitive: re-apply after every re-fit.
- `calibrate` VERIFIED live 2026-10-25 (chunked 1024-token forwards, gufo
  hibernated): saved (33, 8192, 4096) npz -> `runs/transplant/calib`.
- Runbook rebased against `8f74c58`: `minagi/create.py:create(out=...)`
  signature confirmed; `--trunk-lr-mult` confirmed in train.py arg list.

## Ablation gate (from DESIGN.md)
transplanted-init vs random-init mini-AGI, equal character budget on the
trajectory lane: held-out choice accuracy + generic-lane loss. Transplant
must win or we keep random init and keep only the expert-pool seeding.
Note: upstream's own retention evidence strengthened (interleaved new-domain
addition: 100.13% retention, 6/8 lanes improved) — favors the pool-seeding +
unfreeze-at-0.1x plan.

## Notes
- v0 `apply` is conservative: provenance + (next iteration) expert-pool
  seeding from teacher MLPs. Trunk-block init lands only if the ablation
  justifies it — the donor projections exist either way.
- Calibration corpus should mix the trajectory lane with general text
  (PG19-style) so the projection isn't decision-overfit.
- `--save` is required for upstream training commands (dry-run by default).
2026-10-24: user approved disk prune — deleted 4 lemonade-strix-halo.bak tarballs + uv cache prune (13.4GiB); ~ now 34G free. Stale .venv* kept per user. Disk no longer blocks teacher download (~19GB fits).
