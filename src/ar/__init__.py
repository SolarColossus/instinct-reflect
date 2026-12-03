"""auto-research trajectory package.

Schema + logger + byte-stream renderer for decision trajectories.
Stdlib-only so it runs anywhere on the box (training-side deps come later
inside the ROCm finetuning image).
"""
from .schema import Trajectory, Candidate, Outcome, load_jsonl, dump_jsonl
from .logger import TrajectoryLogger
from .render import render_decision_sample, render_stream
