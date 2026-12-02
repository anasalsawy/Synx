"""Adaptive Concurrency manual: the splitting decision is scored; correctness is a gate; scores become training data."""
from synx import scoring
from synx.scoring import SpawnDecision
from synx.store import Store


def D(**k):
    return SpawnDecision(big_r="p.R1", **k)


def test_correct_one_worker_beats_nothing_and_wrong_is_gated():
    one = scoring.score(D(workers=1, useful_workers=1, feasible_parallel=1), correct=True)
    assert "right_one_worker" in one["parts"] and one["reward"] > 0
    fast_wrong = scoring.score(D(workers=3, useful_workers=3, feasible_parallel=3, overlap=1.0), correct=False)
    assert fast_wrong["reward"] < 0 and "useful_overlap" not in fast_wrong["parts"]   # speed never rescues a wrong run


def test_missed_split_punished_unless_capacity_blocked_and_waste_punished():
    miss = scoring.score(D(workers=1, feasible_parallel=3), correct=True)
    assert miss["parts"]["avoidable_serialization"] < 0
    blocked = scoring.score(D(workers=1, feasible_parallel=3, capacity_limited=True), correct=True)
    assert "avoidable_serialization" not in blocked["parts"]
    waste = scoring.score(D(workers=4, useful_workers=1, feasible_parallel=2), correct=True)
    assert waste["parts"]["wasteful_workers"] < 0
    good = scoring.score(D(workers=3, useful_workers=3, feasible_parallel=3, overlap=0.8), correct=True)
    assert good["reward"] > miss["reward"] and good["reward"] > waste["reward"]
    assert scoring.score(D(workers=2, useful_workers=2, feasible_parallel=2, overlap=1), correct=None)["parts"].get("correct") is None


def test_decision_is_stored_rescored_when_the_outcome_arrives_and_scoped(tmp_path):
    s = Store(str(tmp_path / "m.db"))
    d = D(workers=1, feasible_parallel=3)
    sc = scoring.score(d, correct=None)
    s.record_spawn("alice", "t1", {"big_r": d.big_r}, sc, prompt="assignment", completion="<spawn>x</spawn>")
    before = s.spawn_decisions("alice", "t1")[0]["reward"]
    assert s.rescore_task("alice", "t1", correct=True) == 1
    after = s.spawn_decisions("alice", "t1")[0]
    assert after["correct"] == 1 and after["reward"] != before
    assert s.examples("alice")[0]["reward"] == after["reward"]
    assert s.examples("bob") == [] and s.spawn_decisions("bob") == [] and s.rescore_task("bob", "t1", correct=False) == 0
