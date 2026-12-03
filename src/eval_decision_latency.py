#!/usr/bin/env python3
"""decision-v0 latency measurement + optimization (Phase-B latency gate).

The stock comparator needed 3 full LM-likelihood forwards per decision
(358 ms median). decision-v0 is architecturally one forward pass + linear
head (d1-style). This script measures the real per-decision latency of the
fine-tuned model two ways:

  S0  single pass, one sample per forward (warmup excluded)
  S1  batched single pass (padded batch=16), latency amortized per decision

Also re-checks accuracy on the SAME held-out split as train_decision.py
(re-encodes eval samples identically via train_decision.encode/collate).
Inference only, batch<=16, gufo stays up, hipMallocAsync, no pinning.
Output: runs/decision_v0_latency_<ts>.json
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ar.dataset import build_samples, group_split, load_scored
from train_decision import DecisionModel, collate, encode

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ADAPTER = ROOT / "runs/decision-v0"
BATCH = 16


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/exports/scored.jsonl"),
                    help="pinned corpus for a stable split (group_split "
                         "reshuffles when tasks are added — see tick "
                         "2026-10-27 split-drift diagnosis)")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(str(ADAPTER))
    trajs = load_scored([a.data], 0.5)
    samples = build_samples(trajs, augment_orders=2)
    _, ev = group_split(samples)
    print(f"{len(trajs)} trajs -> eval={len(ev)} (decision-v0 latency eval)")

    # rebuild the exact trained architecture (AutoModel + LoRA) + head
    backbone = AutoModel.from_pretrained("LiquidAI/LFM2.5-2.6B",
                                         torch_dtype=torch.bfloat16)
    model = DecisionModel.__new__(DecisionModel)
    torch.nn.Module.__init__(model)
    model.backbone = PeftModel.from_pretrained(backbone, str(ADAPTER))
    model.head = torch.nn.Linear(backbone.config.hidden_size, 1, bias=False)
    model.head.load_state_dict(
        torch.load(ADAPTER / "head.pt", map_location="cpu"))
    model = model.to(DEV).eval()

    pad_id = tok.pad_token_id or tok.eos_token_id
    rows = encode(tok, ev)

    with torch.no_grad():
        # --- S0: single-sample forward, warmup first ---
        for _ in range(3):
            ids, am, sp, _ = (x.to(DEV) for x in collate(rows[:1], pad_id))
            model(ids, am, sp)
        torch.cuda.synchronize()
        s0_times, correct0 = [], 0
        for i, r in enumerate(rows):
            ids, am, sp, _ = (x.to(DEV) for x in collate([r], pad_id))
            t0 = time.perf_counter()
            pred = model(ids, am, sp).argmax(-1).item()
            torch.cuda.synchronize()
            s0_times.append((time.perf_counter() - t0) * 1000)
            correct0 += int(pred == r["label"])
            if (i + 1) % 25 == 0:
                print(f"S0 {i+1}/{len(rows)} running acc {correct0/(i+1):.3f}")
        acc0 = correct0 / len(rows)
        print(f"S0 acc {acc0:.3f} median {statistics.median(s0_times):.1f} ms")

        # --- S1: batched forward (amortized per decision) ---
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
        batches = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
        for b in batches[:2]:  # warmup
            ids, am, sp, _ = (x.to(DEV) for x in
                              collate([rows[i] for i in b], pad_id))
            model(ids, am, sp)
        torch.cuda.synchronize()
        s1_times, correct1, n1 = [], 0, 0
        for b in batches:
            batch_rows = [rows[i] for i in b]
            ids, am, sp, _ = (x.to(DEV) for x in collate(batch_rows, pad_id))
            t0 = time.perf_counter()
            preds = model(ids, am, sp).argmax(-1)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000
            s1_times.extend([dt / len(batch_rows)] * len(batch_rows))
            for k, r in enumerate(batch_rows):
                correct1 += int(preds[k].item() == r["label"])
            n1 += len(b)
        acc1 = correct1 / max(1, n1)
        print(f"S1 acc {acc1:.3f} amortized median "
              f"{statistics.median(s1_times):.1f} ms/decision")

    out = {
        "model": "decision-v0 (LFM2.5-2.6B LoRA + head, single-pass scoring)",
        "single_pass": {"eval_acc": acc0, "n_eval": len(rows),
                        "median_ms": statistics.median(s0_times),
                        "min_ms": min(s0_times), "p95_ms":
                        sorted(s0_times)[int(0.95 * len(s0_times))]},
        "batched_16": {"eval_acc": acc1,
                       "median_ms_per_decision": statistics.median(s1_times),
                       "batch": BATCH},
        "trained_eval_reference": json.load(open(ADAPTER / "eval.json")),
        "stock_reference": json.load(open(
            ROOT / "runs/stock_eval_20261026_231533.json")),
        "device": DEV,
    }
    path = ROOT / "runs" / f"decision_v0_latency_{time.strftime('%Y%m%d_%H%M%S')}.json"
    json.dump(out, open(path, "w"), indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
