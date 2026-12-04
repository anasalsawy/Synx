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


@pytest.mark.asyncio
async def test_user_speaks_again_while_the_first_task_is_still_running(real, tmp_path):
    model, tok = real
    st = Store(str(tmp_path / "m.db"))
    mind = Mind(Engine(model), tok, persona="alice", store=st)
    tb = st.new_task("alice", "baseline")
    base = await speak(mind, "What is two plus two?", tools=TOOLS, l_budget=20, side_budget=20, task=tb)
    await mind.settle()
    t1 = st.new_task("alice", "write notes.txt")
    first = await speak(mind, "Please write notes.txt with my meeting notes.", tools=TOOLS, l_budget=20,
                        side_budget=150, seed=SEED, task=t1)
    assert mind.flows, "the first task's lanes must still be running after its answer was delivered"
    live_before = len(mind.flows)
    t2 = st.new_task("alice", "chat")
    ttft, said, total, _ = await speak(mind, "What is two plus two?", tools=TOOLS, l_budget=20, side_budget=20, task=t2)
    still_running = any(not f.finished for f in mind.flows.values() if f.id)
    print(f"\nfirst answered in {first[2]:.2f}s; second ttft {ttft:.2f}s total {total:.2f}s; "
          f"older flow still running when second answer ended: {still_running} ({live_before} flows)")
    print(f"idle baseline: ttft {base[0]:.2f}s total {base[2]:.2f}s")
    assert said.strip()
    await mind.settle()
    evs = st.task("alice", t1)["events"]
    assert any(e["kind"] == "note" and "spoke again" in str(e["data"]) for e in evs)   # B (owner) was told
    assert st.task("alice", t1)["status"] == "done" and st.task("alice", t2)["status"] == "done"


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
