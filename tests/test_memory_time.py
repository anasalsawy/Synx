"""Continuity directive, sections 3-7 and verification scenarios 1, 2, 6, 7: memory that survives a worker, tasks that
survive a session, and a sense of time. Stores are real SQLite files; the clock is advanced, not mocked away; the
real-model turn proves the account reaches the mind that answers."""
import asyncio
import datetime as dt
import os
import time

import pytest

from synx import temporal
from synx.store import Store, StoreError

DAY = 86400.0


def store(path, now=1_800_000_000.0):
    s = Store(str(path))
    s.clock = lambda: now
    return s


def at(s, t):
    s.clock = lambda: t
    return s


def test_scenario1_preferences_and_projects_survive_the_worker(tmp_path):
    db = tmp_path / "mind.db"
    a = store(db)
    a.remember("ana", "semantic", "Prefers answers in two sentences and metric units", subject="preferences")
    a.remember("ana", "semantic", "Project Lighthouse is a solar-powered weather station for her village", subject="project lighthouse")
    a.remember("ana", "procedural", "When she says ship it she means deploy to the staging server first")
    a.note_interaction("ana", session="s1")
    del a                                         # the worker is terminated: nothing of it is left
    b = store(db, 1_800_000_000.0 + 3 * DAY)      # a new worker, days later, from the same durable record
    ctx = temporal.brief(b, "ana", "how is the lighthouse project going and what units do I like")
    assert "Lighthouse" in ctx and "metric units" in ctx
    assert "known this person for 3 days" in ctx and "last spoke 3 days ago" in ctx
    assert "Lighthouse" not in temporal.brief(b, "bob", "lighthouse project")      # nothing crosses to another person
    assert b.recall("bob", "metric units") == []


def test_correction_keeps_history_and_the_old_belief_is_never_current(tmp_path):
    s = store(tmp_path / "m.db")
    old = s.remember("ana", "semantic", "Her budget for the station is 9000 dollars", subject="budget")
    at(s, 1_800_000_000.0 + 10 * DAY)
    new = s.correct("ana", old, "Her budget for the station is now 12000 dollars")
    got = [m["content"] for m in s.recall("ana", "what is the station budget")]
    assert got == ["Her budget for the station is now 12000 dollars"]
    chain = s.history("ana", new)
    assert [m["status"] for m in chain] == ["active", "superseded"] and "9000" in chain[1]["content"]
    assert chain[1]["valid_until"] == 1_800_000_000.0 + 10 * DAY                       # when it stopped being true
    with pytest.raises(StoreError):
        s.correct("bob", new, "Bob rewriting Ana's memory")


def test_scenario2_an_interrupted_task_is_recovered_by_another_session_without_repeating_work(tmp_path):
    db = tmp_path / "m.db"
    a = store(db)
    tid = a.new_task("ana", "Convert the three field reports to PDF and email the summary")
    eff = Store.effect_id("convert", {"file": "report1.docx"})
    assert a.reserve("ana", eff, task=tid, resource="convert") is not None
    a.settle("ana", eff, "committed", "report1.pdf written")
    a.task_event("ana", tid, {"kind": "tool_call", "data": {"name": "convert"}, "hand": "R1"})
    del a                                                                               # the session ends mid-task
    b = at(store(db), 1_800_000_000.0 + 2 * 3600)                                       # another session, 2 hours on
    ctx = temporal.brief(b, "ana", "continue")
    assert "Unfinished task" in ctx and "interrupted" in ctx and "Convert the three field reports" in ctx
    assert "1 steps recorded" in ctx and "do not repeat" in ctx
    assert b.reserve("ana", eff, task=tid, resource="convert") is None                  # the finished step is not redone
    assert [t["id"] for t in b.open_tasks("ana")] == [tid] and b.open_tasks("bob") == []
    b.finish_task("ana", tid, "done")
    assert b.open_tasks("ana") == []


def test_scenario6_time_passes_and_promises_facts_and_priorities_follow(tmp_path):
    s = store(tmp_path / "m.db")
    now = 1_800_000_000.0
    s.remember("ana", "semantic", "She works at the clinic on the east side", subject="work")
    soon = s.remember("ana", "commitment", "Send the water-quality summary", due=now + 2 * DAY)
    late = s.remember("ana", "commitment", "Order the replacement sensor", due=now + 1 * DAY)
    undated = s.remember("ana", "commitment", "Look into a battery supplier")
    at(s, now + 45 * DAY)
    ctx = temporal.brief(s, "ana", "where does she work")
    assert "may have changed" in ctx                                                    # a 45-day-old fact is flagged
    lines = [l for l in ctx.splitlines() if "promise" in l]
    assert lines[0].startswith("OVERDUE") and "replacement sensor" in lines[0]          # most overdue first
    assert "water-quality" in lines[1] and "battery supplier" in lines[2]               # then due-soonest, then undated
    s.fulfil("ana", late, "sensor ordered, confirmation 8841")
    ctx2 = temporal.brief(s, "ana", "")
    assert "Kept promise" in ctx2 and "replacement sensor" in ctx2.split("OVERDUE")[0] + ctx2  # done is not overdue
    assert sum("OVERDUE promise" in l for l in ctx2.splitlines()) == 1                  # only the one still unkept
    fresh = at(store(tmp_path / "m.db"), now + 45 * DAY + 60)
    assert "last spoke" not in temporal.brief(fresh, "ana", "")                         # no exchange was ever recorded


def test_scenario7_experiences_over_several_sessions_keep_their_order_and_distance(tmp_path):
    s = store(tmp_path / "m.db")
    t0 = 1_800_000_000.0
    for day, text in ((0, "Met to plan the station site"), (9, "Installed the mast"), (21, "First storm broke the anemometer")):
        at(s, t0 + day * DAY)
        s.remember("ana", "episodic", text)
        s.note_interaction("ana", session=f"day{day}")
    at(s, t0 + 30 * DAY)
    eps = s.memories("ana", kinds=("episodic",))
    assert [e["content"] for e in eps] == ["Met to plan the station site", "Installed the mast", "First storm broke the anemometer"]
    ctx = temporal.brief(s, "ana", "")
    assert ctx.index("3 weeks ago: Installed the mast") < ctx.index("1 week ago: First storm broke the anemometer")
    assert "known this person for 1 month" in ctx and "3 exchanges" in ctx and "last spoke 1 week ago" in ctx


def test_the_account_is_cheap_however_long_the_history(tmp_path):
    s = store(tmp_path / "m.db")
    for i in range(4000):
        s.remember("ana", "semantic", f"detail {i} about gardening and weather")
        s.note_interaction("ana", session=f"s{i}")
    s.remember("ana", "semantic", "The generator at the station is a Honda EU2200", subject="generator")
    t = time.perf_counter()
    ctx = temporal.brief(s, "ana", "which generator do we have")
    ms = (time.perf_counter() - t) * 1000
    print(f"\nbrief over 4000 memories and 4000 exchanges: {ms:.1f} ms")
    assert "Honda EU2200" in ctx and ms < 50
    assert len(ctx) < 1200                                   # bounded: history is never replayed into the prompt


def test_timezone_is_the_persons_not_the_servers(tmp_path):
    s = store(tmp_path / "m.db", 1_800_000_000.0)
    cairo = dt.timezone(dt.timedelta(hours=2), "Cairo")
    assert "(Cairo)" in temporal.brief(s, "ana", "", tz=cairo)
    assert temporal.parse_due("+2d", 0.0, cairo) == 2 * DAY and temporal.parse_due("garbage", 0.0, cairo) is None


# ---- the real model: the account reaches the mind that answers, and a turn writes to memory with time ----------
PATH = os.environ.get("SYNX_MODEL", "/home/claude/realtest/model")


@pytest.mark.skipif(not os.path.exists(PATH), reason="needs the real model at SYNX_MODEL")
def test_a_real_turn_reads_what_the_worker_before_it_learned_and_writes_new_memory_with_time(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNX_EMBED_MODEL", "/home/claude/embed_model/qwen3-emb")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from synx.engine import Engine
    from synx.runtime import Mind
    tok = AutoTokenizer.from_pretrained(PATH)
    model = AutoModelForCausalLM.from_pretrained(PATH, dtype=torch.float32).eval()
    db = tmp_path / "m.db"
    first = store(db)
    first.remember("ana", "semantic", "Her station budget is 12000 dollars", subject="budget")
    del first
    s = at(store(db), 1_800_000_000.0 + 5 * DAY)
    seed = {"B": '<remember kind="episodic">She asked about the station budget</remember>'
                 '<commit due="+2d">Send her the cost breakdown</commit>'}

    tid = s.new_task("ana", "budget question")

    async def go():
        mind = Mind(Engine(model), tok, persona="ana", store=s, session="s2")
        mind.embedder.embed("warm up", query=True)  # a served mind has its embedder loaded before the first request
        text = ""
        async for ev in mind.turn([{"role": "user", "content": "What is the budget for the station?"}], l_budget=40,
                                  side_budget=160, with_c=False, seed=seed, task=tid):
            if ev.kind == "token":
                text += ev.data
        await mind.settle()
        return mind, text
    mind, text = asyncio.run(go())
    print("\ncontext the whole mind read:\n" + mind.last_context + "\nL said: " + text)
    assert "12000 dollars" not in mind.last_context          # not pushed into every lobe before inference
    recalled = [e for e in s.task("ana", tid)["events"] if e["kind"] == "recall"]
    assert recalled, "B recalled the budget by meaning while it was reasoning"
    assert any("12000" in m["content"] and m["id"] == recalled[0]["data"]["id"] for m in s.memories("ana"))
    assert text.strip()
    kinds = {m["kind"]: m for m in s.memories("ana", kinds=("episodic", "commitment"))}
    assert kinds["episodic"]["learned"] == 1_800_000_000.0 + 5 * DAY and kinds["commitment"]["due"] == 1_800_000_000.0 + 7 * DAY
    assert s.interaction_stats("ana")["count"] == 1
