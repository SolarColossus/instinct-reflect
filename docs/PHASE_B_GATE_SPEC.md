# Phase B gate specification — decision-model track selection
Audit + rubric + storage plan · 2026-10-15 · task t_b35cb1ef

All facts below were re-verified live on this box today; figures carried from
`docs/ENTRY_TASKS_RESULTS.md` (2026-10-08) are marked as such. Estimates are
marked *(est)*.

---

## 1. Artifact inventory (audited 2026-10-15)

### Project tree `./` (20 GB total on hermes-data PVC)

| Path | Size | What it is | Status |
|---|---|---|---|
| `.venv/` | 9.0 G | torch 2.12.0+rocm7.14, transformers 5.19.0 (native `lfm2_vl`), peft 0.21.2 | works for CPU/data-prep; GPU init segfaults (§4 of ENTRY_TASKS_RESULTS) |
| `data/hf-cache/` | 5.9 G | `LiquidAI/d1-3B` snapshot (051bcc46…), 707 weights | complete, reusable — protect from eviction |
| `runs/transplant/` | 478 M | Phase-C transplant test artifacts (test_calib 240M, test_fit 239M, test_weights) | test outputs only — deletable after Phase-C kickoff |
| `vendor/mini-AGI/` | ~27 M | upstream continual learner (MIT) | source |
| `vendor/d1-code/` | ~1 M | reference modeling_d1/runner/api/prompt/hybrid | source |
| `data/trajectories/` | 23 lines | loop-logged decision trajectories (2026-10-08 + 10-14) | corpus growing |
| `data/exports/scored.jsonl` | 16 lines | scored-corpus export; `runs/.corpus_stamp`: total=23 scored=16 | far below both firing gates (≥200 smoke, ≥5k Phase-B) |
| `data/tasks/` | 3 files | seed + historical task sets | source |
| `scripts/` | 6 files | d1_baseline.py, peft_compat_probe.py, loop_ctl.sh, gufo_hibernate.sh, corpus_status.sh | harness ready |
| `src/` | 6 files | schema/logger/eval, train_decision.py, transplant.py | harness ready |
| `runs/d1_baseline_20261009_001250.json` | — | stock d1-3B CPU baseline: sanity 4/4, median 627 ms, all `output_tokens==0` | the honest zero-shot baseline row of the B-table |

### External dependencies

| Dep | Where | Size | Notes |
|---|---|---|---|
| ROCm 7.15 train image (`llm-train-rocm715`) | **NOT FOUND on any mounted volume** (searched `/opt/lemonade`, maxdepth 3) | ~(est) 15–25 G image | README claims staged at `~/lemonade-strix-halo/llm-train-rocm715/` — that dir does not exist on this PVC. Biggest infra gap for Phase B. |
| Teacher Qwen3.5-9B | Lemonade stack (`/opt/lemonade/.cache/lemonade/bin` 14 G) | (est) 5–7 G weights | serving lane, not on the training critical path |
| mainline llama.cpp | verify inside train container | — | `server-decision.cpp` + `lfm2.py` D1 converter verified in master 2026-10-08 |

### Storage state (corrects the card body — measured `df` today)

| Volume | Size | Used | Free | Note |
|---|---|---|---|---|
| `longhorn/hermes-data` (`~`) | 99 G | 44 G | **55 G (44%)** | **NOT 98% full** — card body is stale |
| `longhorn/local-ai-models` (`/opt/lemonade/.cache/huggingface`) | 541 G | 527 G | **15 G (98%)** | this is the volume the 14 GB warning was about |
| `longhorn/lemonade-options` | 50 G | 14 G | 36 G | mostly `bin/` |
| container overlay `/` | 913 G | 366 G | 502 G | ephemeral |
| `/tmp` (host LV) | 913 G | — | 502 G | scratch lane (does NOT survive pod restart) |

**Prune shortlist on `local-ai-models` (98% volume) — candidates only, owner decides:**
`hub/models--huihui-ai--Huihui-DeepSeek-V4-Flash-0731-abliterated-GGUF` 81 G,
`models--unsloth--Laguna-S-2.1-GGUF` 69 G,
`models--JonathanColetti--Qwen3.8-27B-Uncensored-GGUF` 58 G,
`models--peculiar-ragdoll--Cyber-Tiel-Coder-35B-A3B-GGUF-MTP` 38 G,
`models--armande--Qwen3.6-35B-A3B-Fable-5-Distill-GGUF` 37 G,
`models--mradermacher--Qwen3.8-27B-Uncensored-GGUF` 28 G,
`qwen3.8-flash-next/` 108 G, `diffusion_models/` 64 G.
Any two of the big GGUFs restores >50 G headroom on that volume. None of these are
used by auto-research; keep `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` and the Lemonade bins.

---

## 2. Candidate tracks — measured evidence today

| | B1′ d1-3B in-place (PRIMARY) | B1 LFM2.5-2.6B + head | B2 mini-AGI halt-head |
|---|---|---|---|
| **Decision accuracy** | stock zero-shot sanity 4/4 measured (CPU, `output_tokens=0`); starts from decision-shaped weights; no held-out number yet | head-from-scratch; `train_decision.py` harness proven on 9-traj slice (18 samples, balanced); expected below B1′ at equal budget *(est)* | toy regime: ~0.63 nats held-out, undertrained; halt-head decision head not yet built |
| **Single-forward latency** | CPU warm 627 ms median (min 595) measured; **GPU column UNMEASURED** (ROCm blocker) | same backbone family, text-only → ≤ B1′ at equal ctx; GPU unmeasured | recurrent block × ≤24 rows + expert paging → N forwards per decision, structurally ≥ single-forward |
| **Memory footprint** | full bf16 ≈ 6 G (cache-measured 5.9 G); LoRA r=8 = 12.8 M trainable (0.41%) verified; vision tower = dead weight at text-infer time (~ (est) 0.9–1.5 G) unless VL kept warm | ≈ 5.2 G full, no vision dead weight, smallest resident | trunk tiny (d_model=512) but expert pool paged disk→RAM→VRAM; I/O-heavy |
| **GGUF / NPU compat** | **GREEN (verified in llama.cpp master 2026-10-08):** `D1Model` converter w/ auto-detect + `{arch}.decision.type` keys + `systemone` template; `server-decision.cpp` serves `/v1/systemone`; arch unchanged by LoRA → straight export. Live convert+serve test pending first fine-tune | GREEN day-one (plain `LFM2Model` GGUF, llama.cpp day-one support) + trivial scoring wrapper | **RED:** byte-level recurrent + paged MoE has no GGUF path; PyTorch-only, no NPU lane |
| **Continual-trainability** | LoRA adapters per domain lane; d1's own recipe (weight-avg → seed/mix fine-tune → re-merge) is documented and repeatable; risk: adapter merge drift without replay | same LoRA mechanics, no head-start; classification head + option-token logits need re-derivation | best-in-class by design (trunk-LR-0.1× recipe, 97.3% retention measured upstream); this is the endgame, not the Phase-B deliverable |

Standing decisions this rubric does not reopen: B1′ is PRIMARY (2026-10-08);
vision tower stays as augmentation asset; run backups in parallel so the loop is
never blocked on the primary.

---

## 3. Gate rubric

Criteria are scored 0–2 (0 fail-to-truth, 1 partial, 2 full) **by measurement,
not opinion**. Hard gates H1–H3 are pass/fail regardless of weighted score.

| # | Criterion | Weight | How measured |
|---|---|---|---|
| S1 | Decision accuracy | 30% | held-out choice accuracy on ≥300 held-out scored trajectories (group split by task, options shuffled ×2), vs stock d1-3B zero-shot and vs prompt-based 9B baseline |
| S2 | Single-forward latency | 25% | `d1_baseline.py --device cuda` median ms/decision at ctx≤4k, warm, inside `llm-train-rocm715` (or `llama-server -hf <exported-gguf>` `/v1/systemone`), median over ≥50 probes |
| S3 | Memory footprint | 10% | resident GB at serve time + trainable param count; recorded from probe |
| S4 | GGUF/NPU compatibility | 20% | `convert_hg_to_gguf.py` on the fine-tune → `llama-server /v1/systemone` → answer parity vs transformers path (argmax agreement ≥98% on probe set); NPU-prefill serving attempt logged |
| S5 | Continual-trainability | 15% | 2 sequential LoRA lanes on disjoint domains; forgetting ≤5 pts on lane-1 eval without replay |

**Hard gates (any fail ⇒ track cannot be selected for Phase-B shipping):**
- **H1 — Data:** ≥5,000 scored in-domain trajectories logged and exported (README Phase-B gate). Current: 16 scored. Until met, all runs are *smoke*, not gate runs.
- **H2 — Serve path:** the fine-tune must serve from this box with `output_tokens==0` semantics. GGUF preferred; PyTorch-iGPU acceptable as degraded pass (flags NPU drift, caps S4 at 1).
- **H3 — No-regression:** fine-tuned model must not lose stock sanity probes (the 4-probe set in `d1_baseline.py` must stay 4/4).

**Selection rule.** Weighted score ≥1.5/2 and all hard gates green → track may be
selected. B1′ selected by default if green. If B1′ fails H2 (export/parity) or
S2 >300 ms after GPU measurement, B1 becomes shipping track and B1′ stays on the
PyTorch lane. B2 can only win S5; it cannot pass S2/S4 today — B2 is promoted
only by the Phase-C transplant ablation (equal-character-budget vs random-init),
not by this gate.

### Scoring worksheet (pre-populated; — = measurement pending)

| | S1 (.30) | S2 (.25) | S3 (.10) | S4 (.20) | S5 (.15) | Weighted | Hard gates |
|---|---|---|---|---|---|---|---|
| B1′ | — (prior: 4/4 sanity) | — (CPU 627 ms known) | 2 (6 G, 12.8 M LoRA) | — (master-verified; live test pending) | — | — | H1 pending (16/5000) |
| B1 | — | — | — (est: no vision dead weight) | 2 (day-one) | — | — | H1 pending |
| B2 | — | 0 (N forwards by design) | — | 0 (no GGUF) | — (upstream 97.3% retention) | — | S2/S4 structurally failing today |

**S1 comparator row — prompt-based 9B baseline (2026-11-08, `runs/prompt9b_baseline_20261107_234154.json`, rc=0):**

| comparator | boot slice | loop slice | latency (median) |
|---|---|---|---|
| prompt-based 9B (gufo teacher, chat) | 222/300 = **0.740** (chance 0.167) | 122/142 = **0.859** (chance 0.329) | 4533 ms boot / 5657 ms loop |
| shipped v2 head (tri-compare, for reference) | 1152/1500 = 0.768 | 124/134 = 0.925 | 188.3 ms p50 |

The shipped v2 head beats the prompt baseline on both slices (+2.8 pts boot,
+6.6 pts loop) at ~30× lower median latency. Honest caveats: (1) slices are not
byte-identical (boot is a 300 subsample of the 1500-row half; loop 142 vs 134 —
both from the same seed-0 shared split construction); (2) the teacher is a
reasoning model behind a chat prompt with a content-empty reasoning-tail
fallback — this is the prompt baseline the spec demands, not the design's
no-decode shape. 0 unparseable both slices. Trajectory: traj-20261107-c452f2
(score 0.85).

### Missing measurements blocking the gate (in priority order)

1. **Locate/rebuild `llm-train-rocm715` image** — not on any mounted volume today. Until then zero GPU numbers exist and S1/S2 for all tracks stay open.
2. **GPU latency row** — `d1_baseline.py --device cuda` + `peft_compat_probe.py` fwd/bwd inside that container.
3. **Bootstrap corpus export** — DATASETS.md mix (~50–100k samples, JSONL) via `ar/dataset.py`; also closes the S1 eval-shape gap while in-domain data accrues.
4. **First LoRA fine-tune smoke** on a small SciRiff slice → immediately followed by GGUF convert + serve parity check (closes S4 for B1′).
5. **Continual-lane probe** — two sequential LoRA lanes, measure forgetting (S5).
6. Trajectory mining to H1 (loop is enabled per `data/loop/loop.json`; 23 logged so far — rate needs to ramp or H1 needs an explicit external-data waiver).

---

## 4. Storage-safe plan

### 4.1 Volume policy (what goes where)

| Lane | Volume | Budget |
|---|---|---|
| Code, venv, traj JSONL, exports, docs | `hermes-data` (~) | already there, 20 G; grows <5 G/phase — healthy at 55 G free |
| HF **model** cache for training (d1-3B, any Qwen donor) | `hermes-data`: `./data/hf-cache` (single shared cache dir for BOTH the Hermes side and the train container mount — never a second copy) | 6–13 G |
| HF **datasets** cache (bootstrap mix) | `hermes-data`: `./data/datasets-cache`, then convert once to pre-tokenized Arrow under `data/arrow/` | ≤10 G raw + ≤10 G arrow |
| Checkpoints | `hermes-data`: `runs/<run>/` — **LoRA adapters only (~25–50 MB), never full-weight saves** | ≤2 G |
| Scratch (uv cache, tmp extracts, dataloader spills) | `/tmp` (502 G, host LV) — set `UV_CACHE_DIR=/tmp/uv-cache`, `TMPDIR=/tmp` | free, ephemeral |
| Do NOT write training data to `local-ai-models` (98%) | — | set `HF_HOME` explicitly in the container env so nothing defaults there |

Contingency: if `hermes-data` ever tightens, first moves are `runs/transplant/` test outputs (478 M, deletable) and `.venv` rebuild (9 G, reproducible from the recipe in ENTRY_TASKS_RESULTS §Environment).

### 4.2 Shard caching & low-I/O training

- **One cache, hard links.** `hf_transfer`-free plain `snapshot_download` into the shared cache; train container binds the same path. Never `local_dir` per-run (that's the silent 2× copy).
- **Pre-tokenize once.** `datasets.map(..., num_proc=8, cache_file_names=/tmp/... )` → `save_to_disk(data/arrow/)`; training loads `load_from_disk` only. Raw Parquet is read exactly once ever.
- **During training:** `load_from_disk(data/arrow)` + `dataset_kwargs={}`; `dataloader_num_workers=2`; `logging_steps=10`; `save_strategy="steps"` with `save_total_limit=2` and adapter-only saves. Longhorn replica count 2 → each write doubles; adapter writes keep that to tens of MB.
- **Do not put the Arrow cache on /tmp for the real runs** (pod restart = re-tokenize = re-read of raw shards); /tmp is only for the intermediate `map` cache during the one-time conversion.

### 4.3 De-risking re-download at the Task A3 gate

The A3-class failure mode: training starts → a dataset/model is missing from the
cache → hub download mid-run → network hiccup or hub-side repo change → run dies
and re-downloads. Countermeasures:

1. **Pin revisions now.** Record exact `revision=` (git SHA) for d1-3B (snapshot `051bcc46…`), every bootstrap dataset, and any Qwen donor in `data/cache_manifest.json` with blob list + sizes + sha256. Regenerate `data/hf-cache` tree into the manifest today.
2. **Pre-fetch to the gate before A3 fires**: `hf download <repo> --revision <sha>` for everything in the manifest, *then verify checksums*, *then* `rm -rf .locks`. Gate A3 requires `cache_manifest verify` to pass.
3. **`HF_HUB_OFFLINE=1` + `HF_DATASETS_OFFLINE=1` inside the training container.** After prefetch, any cache miss must fail fast at startup (seconds) instead of silently downloading mid-epoch.
4. **No `--force-download`, no branch refs (`main`)** — SHA only; upstream repos (esp. `open-thoughts`, `nvidia/*`) do update.
5. **Bootstrap mix is small** (~50–100k JSONL rows ≈ (est) 1–4 G raw) — prefetch fits trivially in the 55 G hermes-data free space; there is no reason for A3 to ever touch the network.
6. **`local-ai-models` at 98% is a standing hazard for anything that defaults `HF_HOME` there** — the container entrypoint must export `HF_HOME=./data/hf-cache`; a stray teacher download onto the 98% volume is the other re-download/crash scenario.

---

## 5. Go / No-Go — explicit criteria

**GO for B1′ (default expectation):** all three hold —
1. H1 met (≥5k scored trajectories) or a *written waiver* substitutes the bootstrap mix for the first gate run with in-domain data as a fast-follow;
2. GPU S2 <100 ms median in the ROCm container (or GGUF-served on iGPU), with 4/4 sanity retained;
3. GGUF export of the LoRA-merged fine-tune passes `/v1/systemone` parity ≥98% vs the transformers path.

**GO for B1 (fallback):** B1′ fails criterion 2 or 3 (latency/export), AND B1's text-only GGUF path measures <100 ms with acceptable S1 within 5 pts of B1′. Schedule de-risk only — accept the loss of VL augmentation.

**NO-GO on all tracks (escalate):** GPU still unreachable (image rebuild fails / container GPU access unresolvable) after one attempt at rebuilding `llm-train-rocm715`, OR S2 ≥300 ms for both LFM tracks — then the <100 ms premise of the whole decision-model design is falsified on this hardware, and the Phase-B scope itself must be revisited (smaller distill: d1-omni-600M-shaped, or B2-accelerated path).

**B2 promotion** is NOT this gate's decision — it runs on the Phase-C transplant
ablation (equal-character-budget win vs random init, plus no-forgetting) and
inherits B1′'s serving lane only if it can pass S2/S4, which it cannot today.

**Immediate actions implied (feed downstream cards):** rebuild/locate the ROCm
image; run the GPU probe rows; freeze the cache manifest + prefetch the bootstrap
mix; keep mining trajectories toward H1.
