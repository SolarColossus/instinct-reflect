#!/usr/bin/env python3
"""S5 continual-trainability probe (PHASE_B_GATE_SPEC.md S5, B1 lane shape).

Two sequential LoRA lanes on DISJOINT topic domains, no replay:
  lane 1: train domain A (infra_ops)  -> eval on A-heldout  (acc_before)
  lane 2: resume lane-1 adapter, train domain B (model_research)
          -> eval on A-heldout again  (acc_after)  -> forgetting = before-after
  gate: forgetting <= 5 pts on lane-1 eval.

Reuses train_decision.py verbatim for the model (DecisionModel: LFM2-family
backbone + LoRA + linear scoring head), encode/collate, and the dataset
builders. Head is shared across lanes (same decision task shape).

Domains come from scripts/s5_domain_split_20261106.py (A/B JSONL exports).
CPU sanity: --model hf-internal-testing/tiny-random-LlamaForCausalLM.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from train_decision import DecisionModel, encode, collate  # noqa: E402
from ar.dataset import build_samples, group_split, load_scored  # noqa: E402


def train_lane(model, tok, samples, epochs, lr, tag, dev):
    rows = encode(tok, samples)
    dl = torch.utils.data.DataLoader(
        rows, batch_size=4, shuffle=True,
        collate_fn=lambda r: collate(r, tok.pad_token_id or tok.eos_token_id))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for step, (ids, am, sp, lab) in enumerate(dl):
            ids, am, sp, lab = (x.to(dev) for x in (ids, am, sp, lab))
            mask = lab >= 0
            loss = nn.functional.cross_entropy(model(ids, am, sp)[mask], lab[mask])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"[{tag}] epoch {ep} mean loss {tot/max(1,len(dl)):.4f}", flush=True)


@torch.no_grad()
def eval_acc(model, tok, samples, dev):
    model.eval()
    correct = n = 0
    for s in samples:
        ids, am, sp, lab = collate(encode(tok, [s]), tok.pad_token_id or tok.eos_token_id)
        ids, am, sp, lab = (x.to(dev) for x in (ids, am, sp, lab))
        pred = model(ids, am, sp).argmax(-1).item()
        correct += int(pred == s.label); n += 1
    return correct / max(1, n), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane1", required=True, help="domain A scored JSONL")
    ap.add_argument("--lane2", required=True, help="domain B scored JSONL")
    ap.add_argument("--model", default="LiquidAI/LFM2.5-2.6B")
    ap.add_argument("--out", default="runs/s5_two_lane")
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev} model={a.model}", flush=True)
    tok = __import__("transformers").AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # lane-1 split: A_train / A_eval (group split by task — A_eval is the
    # forgetting probe). lane-2: all of B for training.
    trajs_a = load_scored([a.lane1], a.min_score)
    trajs_b = load_scored([a.lane2], a.min_score)
    samp_a = build_samples(trajs_a, seed=a.seed, augment_orders=2)
    samp_b = build_samples(trajs_b, seed=a.seed, augment_orders=2)
    a_train, a_eval = group_split(samp_a, seed=a.seed)
    print(f"lane1 A: {len(trajs_a)} trajs -> {len(a_train)} train / {len(a_eval)} eval", flush=True)
    print(f"lane2 B: {len(trajs_b)} trajs -> {len(samp_b)} train", flush=True)

    result = {"model": a.model, "epochs": a.epochs, "lr": a.lr,
              "n_A_train": len(a_train), "n_A_eval": len(a_eval),
              "n_B_train": len(samp_b)}
    os.makedirs(a.out, exist_ok=True)

    model = DecisionModel(a.model, lora=True).to(dev)

    t0 = time.time()
    train_lane(model, tok, a_train, a.epochs, a.lr, "lane1-A", dev)
    acc_before, n_ev = eval_acc(model, tok, a_eval, dev)
    result["lane1_A_eval_acc"] = acc_before
    print(f"[lane1] A-eval acc {acc_before:.3f} ({n_ev} samples)", flush=True)
    model.backbone.save_pretrained(os.path.join(a.out, "adapter_lane1"))
    torch.save(model.head.state_dict(), os.path.join(a.out, "head_lane1.pt"))

    # lane 2: same adapter continues (sequential LoRA, no replay of A)
    train_lane(model, tok, samp_b, a.epochs, a.lr, "lane2-B", dev)
    acc_after, _ = eval_acc(model, tok, a_eval, dev)
    b_acc, b_n = eval_acc(model, tok, samp_b[: min(len(samp_b), 60)], dev)  # lane-2 sanity slice
    result["lane2_A_eval_acc"] = acc_after
    result["forgetting_pts"] = round((acc_before - acc_after) * 100, 2)
    result["gate_forgetting_le_5pts"] = bool(result["forgetting_pts"] <= 5.0)
    result["lane2_B_train_slice_acc"] = b_acc
    result["wall_s"] = round(time.time() - t0, 1)
    print(f"[lane2] A-eval acc {acc_after:.3f} -> forgetting {result['forgetting_pts']} pts "
          f"(gate <=5: {result['gate_forgetting_le_5pts']})", flush=True)

    model.backbone.save_pretrained(os.path.join(a.out, "adapter_lane2"))
    torch.save(model.head.state_dict(), os.path.join(a.out, "head_lane2.pt"))
    json.dump(result, open(os.path.join(a.out, "s5_result.json"), "w"), indent=1)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
