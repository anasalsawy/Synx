"""Manual ch. 10: read, write, restart recovery and isolation with distinct personas (no model needed)."""
import threading

import pytest

from synx.store import Store, StoreError


def test_refuses_to_run_without_memory():
    with pytest.raises(StoreError):
        Store("")


def test_boards_append_only_supersede_and_recover_after_restart(tmp_path):
    db = str(tmp_path / "m.db")
    s = Store(db)
    a = s.append("alice", "conversation", "I live in Cairo", author="user")
    s.append("alice", "conversation", "I live in Giza", author="user", supersedes=a)
    s.append("bob", "conversation", "bob's note")
    s2 = Store(db)  # a new process over the same file: the inference worker is disposable, memory is not
    live = [r["content"] for r in s2.snapshot("alice", "conversation")]
    assert live == ["I live in Giza"]
    assert len(s2.snapshot("alice", "conversation", include_superseded=True)) == 2  # audit trail kept
    assert s2.snapshot("bob", "conversation")[0]["content"] == "bob's note"
    assert s2.snapshot("alice", "conversation", after=1) == [r for r in s2.snapshot("alice", "conversation")] and s2.snapshot("alice", "conversation", after=2) == []


def test_isolation_between_personas(tmp_path):
    s = Store(str(tmp_path / "m.db"))
    s.append("alice", "blueprint", "secret plan")
    t = s.new_task("alice")
    s.register_lane("alice", "B1", role="B")
    assert s.snapshot("bob", "blueprint") == [] and s.task("bob", t) is None and s.lanes("bob") == []
    assert not s.cancel_task("bob", t) and s.task("alice", t)["status"] == "running"
    with pytest.raises(StoreError):
        s.snapshot("", "blueprint")
    with pytest.raises(StoreError):
        s.append("alice", "blueprint", "x", supersedes=99)  # cannot supersede what is not there
    s.append("bob", "blueprint", "bob's", )
    with pytest.raises(StoreError):
        s.append("bob", "nonsense", "x")


def test_concurrent_writers_get_distinct_sequence_numbers(tmp_path):
    s = Store(str(tmp_path / "m.db"))
    got = []
    ts = [threading.Thread(target=lambda: got.append(s.append("alice", "sketchpad", "x"))) for _ in range(25)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert sorted(got) == list(range(1, 26))


def test_effect_ledger_blocks_duplicates_and_records_unknown(tmp_path):
    s = Store(str(tmp_path / "m.db"))
    e = Store.effect_id("send_email", {"to": "a@b.c", "body": "hi"})
    assert e == Store.effect_id("send_email", {"body": "hi", "to": "a@b.c"})  # the effect, not the wording
    assert s.reserve("alice", e) and s.reserve("alice", e) is None             # second worker is refused
    assert s.reserve("bob", e)                                                   # another persona's ledger is its own
    s.settle("alice", e, "unknown", "timed out after submit")
    assert s.effect("alice", e)["status"] == "unknown"


def test_lane_failure_stays_unresolved_and_late_verdict_is_delivered_once(tmp_path):
    s = Store(str(tmp_path / "m.db"))
    s.register_lane("alice", "B1", role="B", responsibility="auth", reason="material dimension")
    s.register_lane("alice", "B2", role="B")
    s.finish_lane("alice", "B1", "failed", "ran out of budget")
    s.finish_lane("alice", "B2", "done")
    assert [l["lane"] for l in s.unresolved("alice")] == ["B1"]
    v = s.verdict("alice", "L said the build passed; no build ran", role="L", severity="high")
    assert [x["id"] for x in s.undelivered("alice")] == [v] and s.undelivered("bob") == []
    s.mark_delivered("alice", [v])
    assert s.undelivered("alice") == []
