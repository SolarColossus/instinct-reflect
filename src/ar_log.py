#!/usr/bin/env python3
"""CLI: log a decision, back-patch an outcome, or export training data.

  ar_log.py log --task T --context C --options a=..,b=.. --choice a [--reason R]
  ar_log.py outcome --id ID --success --delta 0.18 [--notes ...] [--score S]
  ar_log.py export --out FILE.jsonl [--min-score 0.6]
  ar_log.py stream --out FILE        (mini-AGI continual-lane byte stream)
"""
import argparse, json, sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ar import Trajectory, Candidate, Outcome, TrajectoryLogger, load_jsonl
from ar.render import render_stream

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "trajectories")


def iter_all(root):
    for name in sorted(os.listdir(root)):
        if name.endswith(".jsonl"):
            yield from load_jsonl(os.path.join(root, name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["log", "outcome", "export", "stream"])
    ap.add_argument("--task"); ap.add_argument("--context", default="")
    ap.add_argument("--options", help="comma-separated id=action pairs")
    ap.add_argument("--choice"); ap.add_argument("--reason", default="")
    ap.add_argument("--id"); ap.add_argument("--success", action="store_true")
    ap.add_argument("--ran", action="store_true")
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--notes", default="")
    ap.add_argument("--score", type=float)
    ap.add_argument("--out")
    ap.add_argument("--min-score", type=float, default=0.0)
    a = ap.parse_args()
    log = TrajectoryLogger(ROOT)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    if a.cmd == "log":
        # candidates separated by "|" (preferred -- actions contain commas);
        # legacy callers used "," (kept for one-off scripts already logged)
        sep = "|" if "|" in a.options else ","
        cands = [Candidate(*s.split("=", 1)) for s in a.options.split(sep)]
        t = Trajectory(task=a.task, context=a.context, candidates=cands,
                       choice=a.choice, reason=a.reason)
        print(log.log(t))
    elif a.cmd == "outcome":
        score = a.score if a.score is not None else (
            min(1.0, max(0.0, 0.5 + 0.5 * a.delta)) if a.success else 0.1)
        log.record_outcome(a.id, Outcome(ran=True, success=a.success,
                                         metric_delta=a.delta, notes=a.notes),
                           score)
        print(f"ok {a.id} score={score:.2f}")
    elif a.cmd == "export":
        trajs = [t for t in iter_all(ROOT) if t.score >= a.min_score]
        with open(a.out, "w", encoding="utf-8") as f:
            for t in trajs:
                f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
        print(f"{len(trajs)} trajectories -> {a.out}")
    elif a.cmd == "stream":
        data = render_stream(iter_all(ROOT))
        with open(a.out, "wb") as f:
            f.write(data)
        print(f"{len(data)} bytes -> {a.out}")


if __name__ == "__main__":
    main()
