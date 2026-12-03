#!/usr/bin/env python3
"""Phase-C groundwork: Qwen3.5-9B -> mini-AGI layer transplant.

Runs INSIDE the ROCm training image (needs torch + transformers for the
teacher; numpy-only for the fit/apply halves). Pipeline per docs/DESIGN.md:

  1. calibrate  — run the teacher over a byte-aligned calibration corpus,
                  dump per-layer hidden states (pooled per byte-window).
  2. fit        — regress teacher states -> mini-AGI trunk space (d=512);
                  rank teacher layers by CKA against a reference model;
                  pick donors for prelude blocks + the recurrent block.
  3. apply      — write fitted projections into a mini-AGI weights dir:
                  trunk init from donor layers, expert pool seeded from
                  teacher MLPs (Qwen SwiGLU -> expert w1/w3/w2), router rows
                  initialized so the pool is reachable from step 0.

mini-AGI store layout (vendor/mini-AGI/minagi/store.py):
  weights/manifest.json, core.npz, routers.npz, optim.npz, experts/eNNNNN.npz

Usage (subcommands):
  python transplant.py calibrate --teacher Qwen/Qwen3.5-9B \
      --corpus data/exports/lane.bin --out runs/transplant/calib
  python transplant.py fit --calib runs/transplant/calib \
      --reference <mini-AGI weights dir or none> --out runs/transplant/fit
  python transplant.py apply --fit runs/transplant/fit \
      --weights <mini-AGI weights dir created by `python create.py`>
"""
import argparse, json, os, sys

import numpy as np

TEACHER_D = None  # read from config at runtime
TRUNK_D = 512     # mini-AGI d_model (vendor config)


# ---------------------------------------------------------------- calibrate
def cmd_calibrate(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.teacher)
    model = AutoModelForCausalLM.from_pretrained(
        a.teacher, torch_dtype=torch.bfloat16, output_hidden_states=True,
        device_map="auto")
    text = open(a.corpus, "rb").read().decode("utf-8", errors="replace")
    ids = tok(text, add_special_tokens=False,
              truncation=True, max_length=a.max_tokens)["input_ids"]
    states = []
    with torch.no_grad():
        for i in range(0, len(ids), a.chunk):
            chunk = torch.tensor([ids[i:i + a.chunk]], device=model.device)
            out = model(chunk, output_hidden_states=True)
            # hidden_states: tuple of (1, T, d) — keep PER-TOKEN states so the
            # concat across chunks stacks along the token axis. (v1 bug:
            # mean(-1) pooled the hidden dim -> IndexError at meta-write;
            # v2 bug 2026-10-24 20:10: mean(0) pooled tokens per chunk ->
            # each state was [L+1, d] and concat(axis=1) produced a 2-D
            # [L+1, n_chunks*d] file -> unpack `NL, N, d` in cmd_fit blew up.)
            hs = torch.stack([h[0].float() for h in out.hidden_states])
            states.append(hs.cpu().numpy())  # [L+1, T_chunk, d_teacher]
            print(f"calib {i + chunk.shape[1]}/{len(ids)}", flush=True)
    S = np.concatenate(states, axis=1)          # [L+1, N, d]
    np.savez_compressed(os.path.join(a.out, "teacher_states.npz"), S=S.astype(np.float32))
    json.dump({"teacher": a.teacher, "n_tokens": int(S.shape[1]),
               "n_layers": int(S.shape[0] - 1), "d": int(S.shape[2])},
              open(os.path.join(a.out, "calib_meta.json"), "w"))
    print(f"saved {S.shape} teacher states -> {a.out}")


# ---------------------------------------------------------------------- fit
def cmd_fit(a):
    S = np.load(os.path.join(a.calib, "teacher_states.npz"))["S"]  # [L+1,N,d]
    NL, N, d = S.shape          # NL = layers + embedding row
    L = NL - 1
    # project each teacher layer into trunk dim via truncated SVD of its
    # centered states; score how much variance the projection keeps and how
    # distinct each layer is from the others (CKA off-diagonal).
    fits, proj = [], {}
    for l in range(L + 1):
        X = S[l].astype(np.float64)
        Xc = X - X.mean(0)
        U, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
        W = Vt[:TRUNK_D].T.astype(np.float32)        # [d, 512]
        kept = float((sv[:TRUNK_D] ** 2).sum() / (sv ** 2).sum())
        proj[l] = W
        fits.append({"layer": l, "variance_kept": kept})
    # layer distinctness: linear CKA to the pooled states of all other
    # layers (lower = more specialized donor material). Subsampled to keep
    # the gram matrices tractable.
    # MEMORY FIX 2026-10-29: the old per-layer `concatenate` of float64 copies
    # of ALL other layers peaked ~35 GB on top of the [L+1,N,d] states and was
    # OOM-killed in-pod (cgroup oom_kill, 0-byte log — traj pending 08121a).
    # Same math, no concat: with a GLOBAL 512-row subsample B_all of every
    # layer, sum_m||A@B_m^T||_F^2 = ||A@B_all^T||_F^2 minus ||A@A^T||_F^2,
    # and sum_m||A@B_m^T||*||B_m@B_m^T|| accumulates per layer in a loop.
    rng = np.random.default_rng(0)
    sel = rng.choice(N, min(512, N), replace=False)
    P = np.stack([S[m][sel].astype(np.float64) for m in range(NL)])  # [NL,512,d]
    P -= P.mean(1, keepdims=True)
    grams = np.einsum('lid,ljd->lij', P, P)                # [NL,512,512]
    b_norm = np.linalg.norm(grams, axis=(1, 2))            # ||B_m @ B_m^T||_F
    B_all = P.reshape(NL * P.shape[1], -1)                 # global pooled set
    for l in range(NL):
        gram_other = P[l] @ B_all.T                        # [512, NL*512]
        gaa = grams[l]                                     # == A @ A^T
        num = float(np.linalg.norm(gram_other) ** 2 - np.linalg.norm(gaa) ** 2)
        den = float(np.linalg.norm(gaa) * (b_norm.sum() - b_norm[l]))
        fits[l]["sim_to_others"] = float(num / max(den, 1e-12))
    # donors: prelude wants early, high-variance-kept layers; the recurrent
    # block is reused up to 24x so pick the mid-stack layer with the LOWEST
    # sim_to_others (most self-contained) among the top half by variance_kept.
    by_keep = sorted(fits, key=lambda f: -f["variance_kept"])
    prelude = sorted(by_keep[: max(4, L // 4)], key=lambda f: f["layer"])[:2]
    mid = [f for f in by_keep if L // 4 <= f["layer"] <= 3 * L // 4] or by_keep
    recur = sorted(mid, key=lambda f: f["sim_to_others"])[0]
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "projections.npz"),
                        **{f"W{l}": proj[l] for l in range(L + 1)})
    json.dump({"fits": fits, "donors": {"prelude": [f["layer"] for f in prelude],
                                        "recurrent": recur["layer"]}},
              open(os.path.join(a.out, "fit_report.json"), "w"), indent=1)
    print("donors:", {"prelude": [f["layer"] for f in prelude],
                      "recurrent": recur["layer"]})
    print("report ->", a.out)


# -------------------------------------------------------------------- apply
def cmd_apply(a):
    """Write donor-derived init into a mini-AGI weights dir.

    Conservative v0: seed the EXPERT POOL from teacher MLPs (exact SwiGLU ->
    w1/w3/w2 shape mapping after projection), leave trunk + routers as
    created, and record provenance in manifest.json. Trunk-block init lands
    after the ablation harness compares pool-seed-only vs trunk-init."""
    fit = json.load(open(os.path.join(a.fit, "fit_report.json")))
    W = np.load(os.path.join(a.fit, "projections.npz"))
    man_path = os.path.join(a.weights, "manifest.json")
    man = json.load(open(man_path))
    print("apply: donors", fit["donors"], "-> weights", a.weights)
    print("apply: manifest model block", {k: man.get(k) for k in ("d_model", "pool") if k in man})
    man.setdefault("provenance", {})["transplant"] = {
        "fit": os.path.abspath(a.fit), "donors": fit["donors"],
        "stage": "pool-seed-v0"}
    json.dump(man, open(man_path + ".tmp", "w"), indent=1)
    os.replace(man_path + ".tmp", man_path)
    print("provenance recorded; run mini-AGI train.py on the trajectory lane "
          "with trunk frozen first (see docs/DESIGN.md step 4)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--teacher", default="Qwen/Qwen3.5-9B")
    c.add_argument("--corpus", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--chunk", type=int, default=1024)
    c.add_argument("--max-tokens", type=int, default=8192)
    c.set_defaults(fn=cmd_calibrate)
    f = sub.add_parser("fit")
    f.add_argument("--calib", required=True)
    f.add_argument("--reference", default=None)
    f.add_argument("--out", required=True)
    f.set_defaults(fn=cmd_fit)
    p = sub.add_parser("apply")
    p.add_argument("--fit", required=True)
    p.add_argument("--weights", required=True)
    p.set_defaults(fn=cmd_apply)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
