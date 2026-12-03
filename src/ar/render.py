"""Render trajectories as text for training.

Two consumers:
  * decision-model fine-tune set: one sample per trajectory, candidates
    shuffled (d1 recipe), the chosen action is the label.
  * mini-AGI continual lane: plain byte stream, no labels — the model just
    reads its own decision history like any other corpus lane.
"""
from __future__ import annotations

import random
from .schema import Trajectory

CHOSEN = "=> chosen:"


def render_decision_sample(t: Trajectory, rng: random.Random | None = None,
                           seed: int | None = None) -> tuple[str, int]:
    """Return (text, label_index). Candidates shuffled; label = index of the
    chosen candidate in the shuffled order."""
    rng = rng or random.Random(seed)
    order = list(t.candidates)
    rng.shuffle(order)
    label = next(i for i, c in enumerate(order) if c.id == t.choice)
    lines = [f"task: {t.task}", f"state: {t.context}", "options:"]
    for i, c in enumerate(order):
        lines.append(f"[{i}] {c.action}")
    lines.append(f"{CHOSEN} [{label}]")
    return "\n".join(lines), label


def verification_status(t: Trajectory) -> str:
    """Effective v2 verification status with the backfill-era default:
    rows written before verification existed whose outcome actually ran
    were outcome-verified by backend metrics (the loop only back-patches
    after real runs) -> treat as verified. Anything else is unverified."""
    st = (t.verification or {}).get("status")
    if st:
        return st
    return "verified" if t.outcome.ran else "unverified"


def render_stream(trajs) -> bytes:
    """mini-AGI lane: deterministic, label-free byte serialization.

    Epistemic marker (REFLECTION_POISONING M1): every block carries
    [verified]/[unverified] so the continual reader can learn outcome-trust
    as a feature instead of silently absorbing unconfirmed claims.
    External rows additionally carry their provenance generator so the
    lane is auditable without opening the JSONL.
    """
    parts = []
    for t in trajs:
        status = verification_status(t)
        prov = (t.provenance or {}).get("generator")
        prov_str = f" gen={prov}" if prov else ""
        parts.append(f"<decision [{status}]{prov_str}>\n"
                     f"task: {t.task}\nstate: {t.context}\n")
        for c in t.candidates:
            parts.append(f"option {c.id}: {c.action}\n")
        parts.append(f"chosen: {t.choice}\n")
        if t.reason:
            parts.append(f"reason: {t.reason}\n")
        if t.outcome.ran:
            parts.append(f"outcome: ran={t.outcome.ran} "
                         f"success={t.outcome.success} "
                         f"delta={t.outcome.metric_delta} {t.outcome.notes}\n")
        parts.append("</decision>\n")
    return "".join(parts).encode("utf-8")
