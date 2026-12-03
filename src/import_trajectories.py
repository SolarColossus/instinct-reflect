#!/usr/bin/env python3
"""Import fully-known trajectories (decision + outcome already recorded) from
a JSON array file — used for historical decisions mined from past sessions."""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from ar import Trajectory, Candidate, Outcome, TrajectoryLogger

def main():
    src = sys.argv[1]
    log = TrajectoryLogger()
    n = 0
    for d in json.load(open(src, encoding="utf-8")):
        t = Trajectory(
            task=d["task"], context=d.get("context", ""),
            candidates=[Candidate(k, v) for k, v in d["options"].items()],
            choice=d["choice"], reason=d.get("reason", ""),
            outcome=Outcome(**d.get("outcome", {})), score=d.get("score", 0.0),
            ts=d.get("ts", ""))
        log.log(t)
        n += 1
    print(f"imported {n} trajectories")

if __name__ == "__main__":
    main()
