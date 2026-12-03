"""Build the Phase-B decision fine-tune dataset from trajectory JSONL.

Pure stdlib: runs both here (data prep / inspection) and inside the ROCm
training image. Format matches ar.render.render_decision_sample so the eval
and the training see identical prompts.

Splitting is by TASK (group split): the same task with different candidate
orders must not straddle train/eval, or accuracy is a lie.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from .schema import Trajectory, load_jsonl
from .render import render_decision_sample


@dataclass
class Sample:
    prompt: str      # task/state/options..., ends before "=> chosen:"
    label: int       # index of chosen option in the SHUFFLED order
    n_options: int
    score: float
    task: str
    traj_id: str


def _stable_seed(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def build_samples(trajs, seed: int = 0, augment_orders: int = 1):
    """One sample per trajectory (or `augment_orders` shuffled variants)."""
    out = []
    for t in trajs:
        for v in range(augment_orders):
            rng = random.Random(seed + _stable_seed(t.id) + v)
            text, label = render_decision_sample(t, rng=rng)
            prompt, _, _ = text.partition("=> chosen:")
            out.append(Sample(prompt=prompt, label=label,
                              n_options=len(t.candidates), score=t.score,
                              task=t.task, traj_id=t.id))
    return out


def group_split(samples, eval_frac=0.25, seed=0):
    """Split by task group; deterministic."""
    tasks = sorted({s.task for s in samples})
    rng = random.Random(seed)
    rng.shuffle(tasks)
    n_eval = max(1, int(len(tasks) * eval_frac)) if tasks else 0
    eval_tasks = set(tasks[:n_eval])
    train = [s for s in samples if s.task not in eval_tasks]
    ev = [s for s in samples if s.task in eval_tasks]
    return train, ev


def load_scored(paths, min_score=0.5):
    trajs = []
    for p in paths:
        trajs += [t for t in load_jsonl(p) if t.score >= min_score]
    return trajs
