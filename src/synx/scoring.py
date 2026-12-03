"""Scoring a big R's splitting decision (Adaptive Concurrency manual; ch. 11 and 12 of the main manual).

Big R is the accountable policy for how many small r work on its assignment. The record keeps what the
manual lists: the initial worker count, the feasible alternatives, actual overlap, dependencies, capacity
and completion time. The score rewards a correct one-worker decision and useful expansion and penalises
avoidable under-splitting and wasteful over-splitting; correctness is a gate: a wrong result fails whatever
the speed. The coefficients are the manual's illustrative ones, not approved values: they are parameters.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

ILLUSTRATIVE = dict(correct=40.0, preserved=10.0, overlap=15.0, serial=-15.0, idle_worker=-5.0,
                    right_one=10.0, wrong=-50.0, alpha=0.7, beta=0.3)


@dataclass
class SpawnDecision:
    big_r: str
    initial_workers: int = 1
    workers: int = 1                 # total small r this big R ran (initial + spawned)
    useful_workers: int = 1          # those that made a call or wrote something of substance
    feasible_parallel: int = 1       # most workers that could usefully have run at once (C's verdict)
    overlap: float = 0.0             # share of working steps in which two or more workers ran together
    dependencies: list = field(default_factory=list)
    capacity: int = 0                # hands the runtime allowed
    capacity_limited: bool = False   # a worker was wanted and the runtime had no room
    completion_steps: int = 0
    objections: list = field(default_factory=list)  # C's split objections made while the work ran


def score(d: SpawnDecision, *, correct: bool | None, global_score: float = 0.0, coef: dict | None = None) -> dict:
    """Local score for the big R's decision, combined with the task's global score as the manual proposes:
    R_i = alpha * local_i + beta * global. ``correct`` None means no independent outcome yet (no credit)."""
    c = {**ILLUSTRATIVE, **(coef or {})}
    local = 0.0
    parts = {}
    if correct is False:
        local = c["wrong"]
        parts["correctness_gate"] = c["wrong"]  # a fast wrong run is never rewarded
    else:
        if correct:
            parts["correct"] = c["correct"]
            parts["preserved"] = c["preserved"]
        if d.feasible_parallel <= 1 and d.workers == 1:
            parts["right_one_worker"] = c["right_one"]
        if d.workers > 1 and d.useful_workers > 1:
            parts["useful_overlap"] = c["overlap"] * d.overlap
        missed = max(0, d.feasible_parallel - d.workers)
        if missed and not d.capacity_limited:  # not punished for work blocked by genuine capacity limits
            parts["avoidable_serialization"] = c["serial"] * missed
        idle = max(0, d.workers - max(d.useful_workers, 1))
        if idle:
            parts["wasteful_workers"] = c["idle_worker"] * idle
        local = sum(parts.values())
    reward = c["alpha"] * local + c["beta"] * global_score
    return {"local": local, "global": global_score, "reward": reward, "parts": parts, "decision": asdict(d)}


def role_score(role: str, *, useful: bool, objections: int, correct: bool | None, global_score: float = 0.0,
               coef: dict | None = None) -> dict:
    """Local score for L, B or a small r (the big R has its own, ``score``), mixed with the task's global score:
    R_i = alpha * local_i + beta * global. A role is credited for doing useful work, charged for the objections
    C directed at it, and a wrong final result is a gate for everyone."""
    c = {**ILLUSTRATIVE, **(coef or {})}
    parts = {}
    if correct is False:
        parts["correctness_gate"] = c["wrong"]
    else:
        if useful:
            parts["useful"] = c["overlap"]
        if correct:
            parts["correct"] = c["correct"] / 2
        if objections:
            parts["objected_to"] = c["serial"] * objections
    local = sum(parts.values())
    return {"role": role, "local": local, "global": global_score,
            "reward": c["alpha"] * local + c["beta"] * global_score, "parts": parts}
