#!/usr/bin/env python3
"""Phase-B decision-model fine-tune: LFM2.5 backbone + option-scoring head.

d1-style: no generation. Each candidate is scored by (last hidden state ->
linear head) on "prompt + option text"; cross-entropy over the option scores,
label = chosen index. Variable option counts handled per-sample.

Runs inside the staged ROCm image (llm-train-rocm715, /opt/venv):
    python train_decision.py --data data/exports/scored.jsonl \
        --model LiquidAI/LFM2.5-2.6B --out runs/decision-v0
Smoke test without a GPU-sized model:
    python train_decision.py --model hf-internal-testing/tiny-random-LlamaForCausalLM ...
"""
import argparse, json, os, sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar.dataset import build_samples, group_split, load_scored


class DecisionModel(nn.Module):
    def __init__(self, backbone_name, lora=True):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(
            backbone_name, torch_dtype=torch.bfloat16)
        h = self.backbone.config.hidden_size
        self.head = nn.Linear(h, 1, bias=False)
        if lora:
            from peft import LoraConfig, get_peft_model
            # 'conv' alone suffix-matches the Lfm2ShortConv CONTAINER (not a
            # supported module type) -> PEFT ValueError. 'conv.conv' matches
            # only the inner Conv1d; w1/w2/w3 are the LFM2 FF linears.
            tgt = ["q_proj", "v_proj", "k_proj", "o_proj",
                   "out_proj", "in_proj", "conv.conv",
                   "w_proj", "w1", "w2", "w3"]  # lfm2 + generic names
            exist = {n.rsplit(".", 1)[-1] for n, _ in
                     self.backbone.named_modules()}
            cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                             target_modules=[t for t in tgt if t in exist],
                             task_type="FEATURE_EXTRACTION")
            self.backbone = get_peft_model(self.backbone, cfg)
            self.backbone.print_trainable_parameters()

    def forward(self, input_ids, attention_mask, option_spans):
        """option_spans: [B, max_opts, 2] — (start, end_exclusive) token span
        of each option inside the sequence; -1 pads."""
        out = self.backbone(input_ids=input_ids,
                            attention_mask=attention_mask).last_hidden_state
        b, h = out.shape[0], out.shape[-1]
        # per-option scoring: mean-pool over each option span, then head
        mo = option_spans.shape[1]
        opt_vec = torch.zeros(b, mo, h, device=out.device, dtype=torch.float32)
        for i in range(b):
            for j in range(mo):
                s, e = option_spans[i, j].tolist()
                if s >= 0:
                    opt_vec[i, j] = out[i, s:e].float().mean(0)
        return self.head(opt_vec).squeeze(-1)  # [B, max_opts]


def encode(tokenizer, samples, max_len=1024):
    """One sequence per sample: prompt + all option texts; spans recorded."""
    rows = []
    for s in samples:
        enc = tokenizer(s.prompt, truncation=True, max_length=max_len)
        ids = list(enc["input_ids"])
        spans = []
        for j in range(s.n_options):
            opt = f"[{j}]"
            tok = tokenizer(opt, add_special_tokens=False)["input_ids"]
            start = -1
            for k in range(len(ids) - len(tok) + 1):
                if ids[k:k + len(tok)] == tok:
                    start = k
                    break
            spans.append((start, start + len(tok)) if start >= 0 else (-1, -1))
        rows.append({"ids": ids, "spans": spans, "label": s.label})
    return rows


def collate(rows, pad_id):
    mx = max(len(r["ids"]) for r in rows)
    mmo = max(len(r["spans"]) for r in rows)
    b = len(rows)
    ids = torch.full((b, mx), pad_id, dtype=torch.long)
    am = torch.zeros(b, mx, dtype=torch.long)
    sp = torch.full((b, mmo, 2), -1, dtype=torch.long)
    lab = torch.full((b,), -1, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r["ids"])] = torch.tensor(r["ids"])
        am[i, :len(r["ids"])] = 1
        sp[i, :len(r["spans"])] = torch.tensor(r["spans"])
        lab[i] = r["label"]
    return ids, am, sp, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--model", default="LiquidAI/LFM2.5-2.6B")
    ap.add_argument("--out", default="runs/decision-v0")
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--no-lora", action="store_true")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    trajs = load_scored(a.data, a.min_score)
    samples = build_samples(trajs, augment_orders=2)
    train, ev = group_split(samples)
    print(f"{len(trajs)} trajs -> {len(train)} train / {len(ev)} eval samples")

    model = DecisionModel(a.model, lora=not a.no_lora).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr)
    tr_rows = encode(tok, train)
    dl = DataLoader(tr_rows, batch_size=4, shuffle=True,
                    collate_fn=lambda r: collate(r, tok.pad_token_id
                                                 or tok.eos_token_id))
    model.train()
    for ep in range(a.epochs):
        tot = 0.0
        for step, (ids, am, sp, lab) in enumerate(dl):
            ids, am, sp, lab = (x.to(dev) for x in (ids, am, sp, lab))
            mask = lab >= 0
            scores = model(ids, am, sp)
            loss = nn.functional.cross_entropy(scores[mask], lab[mask])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
            if step % 10 == 0:
                print(f"ep{ep} step{step} loss {loss.item():.4f}")
        print(f"epoch {ep} mean loss {tot/max(1,len(dl)):.4f}")

    # eval
    model.eval()
    correct = n = 0
    with torch.no_grad():
        for s in ev:
            ids, am, sp, lab = collate(encode(tok, [s]),
                                       tok.pad_token_id or tok.eos_token_id)
            ids, am, sp, lab = (x.to(dev) for x in (ids, am, sp, lab))
            pred = model(ids, am, sp).argmax(-1).item()
            correct += int(pred == s.label); n += 1
    acc = correct / max(1, n)
    print(f"EVAL choice accuracy {acc:.3f} ({correct}/{n}) "
          f"chance {sum(1/s.n_options for s in ev)/max(1,len(ev)):.3f}")
    os.makedirs(a.out, exist_ok=True)
    # DecisionModel is a plain nn.Module (backbone + head): save the LoRA
    # adapter via the PEFT model and the head via state_dict (a plain
    # model.save_pretrained() does not exist here — caught by the tiny smoke).
    if hasattr(model.backbone, "save_pretrained"):
        model.backbone.save_pretrained(a.out)
    torch.save(model.head.state_dict(), os.path.join(a.out, "head.pt"))
    tok.save_pretrained(a.out)
    json.dump({"eval_acc": acc, "n_eval": n, "model": a.model},
              open(os.path.join(a.out, "eval.json"), "w"))


if __name__ == "__main__":
    main()
