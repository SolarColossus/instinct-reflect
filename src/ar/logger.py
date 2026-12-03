"""Append-only JSONL trajectory logger with outcome back-patching."""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from .schema import Trajectory, Outcome


class TrajectoryLogger:
    """One file per day under data/trajectories/. Append-only + fsync per
    line: the research loop may die mid-experiment and we must not lose the
    decision that was made."""

    def __init__(self, root: str = "data/trajectories"):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, ts: str) -> str:
        return os.path.join(self.root, f"trajectories-{ts[:10]}.jsonl")

    def log(self, t: Trajectory) -> str:
        # v2 write-time stamping (REFLECTION_POISONING M1): nothing is
        # verified at write time; verification arrives only via
        # record_outcome (backend metric). Provenance names the organ.
        if t.verification is None:
            t.verification = {"status": "unverified", "method": "none",
                              "verified_at": None}
        if t.provenance is None:
            t.provenance = {"generator": "loop-tick", "external": False,
                            "parent_traj": None, "reflection_of": None,
                            "superseded_by": None}
        if t.v is None:
            t.v = 2
        with self._lock:
            path = self._path(t.ts)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
        return t.id

    def record_outcome(self, traj_id: str, outcome: Outcome, score: float):
        """Back-patch outcome+score once the experiment has run."""
        with self._lock:
            for name in sorted(os.listdir(self.root)):
                if not name.endswith(".jsonl"):
                    continue
                path = os.path.join(self.root, name)
                lines = open(path, encoding="utf-8").read().splitlines()
                for i, line in enumerate(lines):
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    if d.get("id") == traj_id:
                        d["outcome"] = outcome.__dict__ if hasattr(outcome, "__dict__") else outcome
                        d["score"] = score
                        # outcome back-patch IS the backend-metric
                        # verification event (schema v2 / poisoning M1)
                        ver = d.get("verification") or {
                            "status": "unverified", "method": "none",
                            "verified_at": None}
                        ver["status"] = "verified" if outcome.ran else "unverified"
                        ver["method"] = "backend-metric" if outcome.ran else "none"
                        ver["verified_at"] = (
                            datetime.now(timezone.utc).isoformat(timespec="seconds")
                            if outcome.ran else None)
                        d["verification"] = ver
                        lines[i] = json.dumps(d, ensure_ascii=False)
                        tmp = path + ".tmp"
                        with open(tmp, "w", encoding="utf-8") as f:
                            f.write("\n".join(lines) + "\n")
                        os.replace(tmp, path)
                        return True
        raise KeyError(traj_id)
