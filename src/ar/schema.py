"""Decision-trajectory data model — see docs/TRAJECTORY_SCHEMA.md."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone


@dataclass
class Candidate:
    id: str
    action: str


@dataclass
class Outcome:
    ran: bool = False
    success: bool = False
    metric_delta: float = 0.0
    notes: str = ""


@dataclass
class Trajectory:
    task: str
    context: str
    candidates: list[Candidate]
    choice: str
    reason: str = ""
    outcome: Outcome = field(default_factory=Outcome)
    score: float = 0.0
    id: str = ""
    ts: str = ""
    # v2 optional fields (docs/TRAJECTORY_SCHEMA_V2.md); omitted from
    # serialization while unset so v1 rows round-trip byte-compatible.
    v: int | None = None
    verification: dict | None = None
    provenance: dict | None = None
    rationale_src: str | None = None
    confidence_src: str | None = None

    def __post_init__(self):
        if not self.ts:
            self.ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not self.id:
            stamp = self.ts[:10].replace("-", "")
            self.id = f"traj-{stamp}-{random.randint(0, 0xFFFFFF):06x}"
        self.validate()

    def validate(self):
        ids = [c.id for c in self.candidates]
        if len(ids) < 2:
            raise ValueError("need >=2 candidates")
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate candidate ids: {ids}")
        if self.choice not in ids:
            raise ValueError(f"choice {self.choice!r} not in candidates")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score out of range: {self.score}")

    def to_dict(self) -> dict:
        d = asdict(self)
        # omit v2 fields that were never set -> v1 rows stay byte-identical
        return {k: v for k, v in d.items() if v is not None}

    @classmethod
    def from_dict(cls, d: dict) -> "Trajectory":
        cands = [Candidate(**c) for c in d["candidates"]]
        outcome = Outcome(**d.get("outcome", {}))
        return cls(candidates=cands, outcome=outcome, **{
            k: d[k] for k in
            ("task", "context", "choice", "reason", "score", "id", "ts",
             "v", "verification", "provenance",
             "rationale_src", "confidence_src")
            if k in d})


def load_jsonl(path) -> list[Trajectory]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    out.append(Trajectory.from_dict(json.loads(line)))
                except Exception as e:  # noqa: BLE001
                    raise ValueError(f"{path}:{n}: {e}") from None
    return out


def dump_jsonl(trajs, path):
    with open(path, "w", encoding="utf-8") as f:
        for t in trajs:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
