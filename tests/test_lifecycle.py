"""Independent lifecycles: conversation does not wait for execution, and execution does not wait for conversation."""
import asyncio
import time

import pytest

from synx.engine import Engine
from synx.runtime import Mind
from synx.store import Store

TOOLS = [{"type": "function", "function": {"name": "write_file", "parameters": {}}}]
LONG = "Check the notes, then the folder, then the format, then write it. " * 6
SEED = {"L": "Starting on it. ", "B": LONG + ' <assign name="edit">write the file notes.txt</assign>',
        "R": '<tool_call>{"name": "write_file", "arguments": {"path": "notes.txt"}}</tool_call>'}


async def speak(mind, text, **kw):
    t0, first, said, done = time.perf_counter(), None, "", None
    async for e in mind.turn([{"role": "user", "content": text}], **kw):
        if e.kind == "token":
            first = first or time.perf_counter() - t0
            said += e.data
        if e.kind == "done":
            done = e
    return first, said, time.perf_counter() - t0, done


def events(st, tid):
    return st.task("alice", tid)["events"]


@pytest.mark.asyncio
async def test_one_standing_L_routes_follow_ups_status_modification_and_cancellation_to_the_right_task(real, tmp_path):
    """Two unrelated tasks run. A conversational question touches neither; status is answered from the task list L is
    given; a modification reaches only the task it concerns; cancelling one task leaves the other running; there is
    only ever one logical L. (L's routing words are seeded: this is a mechanism test, not natural behaviour.)"""
    model, tok = real
    st = Store(str(tmp_path / "m.db"))
    mind = Mind(Engine(model), tok, persona="alice", store=st)
    ta = st.new_task("alice", "write notes.txt")
    await speak(mind, "Please write notes.txt with my meeting notes.", tools=TOOLS, l_budget=12, side_budget=200, seed=SEED, task=ta)
    tb = st.new_task("alice", "write budget.txt")                      # unrelated: its own task, its own owner
    await speak(mind, "Also write budget.txt with my monthly budget.", tools=TOOLS, l_budget=12, side_budget=200, seed=SEED, task=tb)
    assert ta in mind.by_task and tb in mind.by_task
    # conversational question: nothing is passed to either task
    tc = st.new_task("alice", "chat")
    _, said, _, _ = await speak(mind, "What is two plus two?", tools=TOOLS, l_budget=20, side_budget=20, task=tc)
    assert said.strip() and not [e for e in events(st, ta) + events(st, tb) if "the person added" in str(e.get("data"))]
    # status: L is shown both tasks, with ids and state, by the mind's own account of the moment
    assert ta in mind.last_context and tb in mind.last_context and "running" in mind.last_context
    # modification of A only
    td = st.new_task("alice", "modify")
    await speak(mind, "For the notes, use headings.", tools=TOOLS, l_budget=40, side_budget=20, task=td,
                seed={"L": f'Passing that on. <to_task id="{ta}">use headings in notes.txt</to_task>'})
    assert any("the person added" in str(e.get("data")) for e in events(st, ta))
    assert not any("the person added" in str(e.get("data")) for e in events(st, tb))
    # cancellation of B only
    te = st.new_task("alice", "cancel")
    await speak(mind, "Forget the budget.", tools=TOOLS, l_budget=40, side_budget=20, task=te,
                seed={"L": f'Stopping that. <cancel_task id="{tb}"/>'})
    await mind.settle()
    assert st.task("alice", tb)["status"] == "cancelled"                  # not reported as done
    assert st.task("alice", ta)["status"] == "done"                       # A was not touched by it
    assert not [l for l in st.lanes("alice") if l["role"] == "L" and l["lane"] != "alice.L"]   # one logical L
    assert len([l for l in st.lanes("alice") if l["role"] == "L"]) == 1


@pytest.mark.asyncio
async def test_call_issued_after_the_answer_is_delivered_later_and_survives_restart(real, tmp_path):
    model, tok = real
    db = str(tmp_path / "m.db")
    st = Store(db)
    mind = Mind(Engine(model), tok, persona="alice", store=st)
    t1 = st.new_task("alice", "write notes.txt")
    _, _, _, done = await speak(mind, "Please write notes.txt.", tools=TOOLS, l_budget=8, side_budget=60, seed=SEED, task=t1)
    await mind.settle()                                   # the work ends on its own, after the response
    pend = Store(db).pending_calls("alice")                # a restarted process still knows what is owed
    assert len(pend) >= 1 or done.data["calls"]
    restarted = Mind(Engine(model), tok, persona="alice", store=Store(db))
    calls = restarted.deliver_calls()
    assert Store(db).pending_calls("alice") == []         # delivered once, not twice
    assert calls or done.data["calls"]


@pytest.mark.asyncio
async def test_a_killed_worker_leaves_interrupted_not_done_and_nothing_is_lost(real, tmp_path):
    """Process death is simulated by cancelling the flow mid-way; a new Store/Mind over the same file must report the
    truth: interrupted work is not 'done', its lanes are unresolved, calls already issued are still owed."""
    model, tok = real
    db = str(tmp_path / "m.db")
    st = Store(db)
    mind = Mind(Engine(model), tok, persona="alice", store=st)
    t1 = st.new_task("alice", "write notes.txt")
    await speak(mind, "Please write notes.txt.", tools=TOOLS, l_budget=8, side_budget=400, seed=SEED, task=t1)
    for _ in range(400):                      # wait until a lane has actually issued its call
        if any(e["kind"] == "tool_call" for e in st.task("alice", t1)["events"]):
            break
        await asyncio.sleep(0.1)
    for f in list(mind.flows.values()):
        f.task.cancel()                        # the worker dies here
    await asyncio.sleep(0.2)
    st2 = Store(db)
    st2.clock = lambda: __import__("time").time() + 1000      # time passes while no worker runs
    assert st2.recover("alice") == [t1]
    t = st2.task("alice", t1)
    assert t["status"] == "interrupted"                                         # never reported as done
    assert [l for l in st2.lanes("alice") if l["status"] == "failed"]            # unresolved responsibility remains
    assert not [l for l in st2.lanes("alice") if l["status"] == "active"]
    assert any(c["call"]["name"] == "write_file" for c in st2.pending_calls("alice"))  # the issued call is still owed
