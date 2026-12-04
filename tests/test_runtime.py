import time

import pytest

from synx.engine import Engine
from synx.runtime import Mind, SpeechFilter


def test_speech_filter_hides_control_blocks():
    f = SpeechFilter()
    pieces = ["Hel", "lo <b", "_lane name=\"x\">scope", "</b_lane> there <", "b ok"]
    said = "".join(f.feed(p) for p in pieces) + f.flush()
    assert said == "Hello  there <b ok"


@pytest.mark.asyncio
async def test_a_real_turn_streams_l_only_while_b_and_c_think_beside_it(real):
    model, tok = real
    mind = Mind(Engine(model), tok)
    msgs = [{"role": "user", "content": "My name is Mona and my launch is on 14 March. Which month is my launch in?"}]
    t0, spoken, kinds, first = time.time(), "", [], None
    async for ev in mind.turn(msgs, l_budget=40, side_budget=40):
        kinds.append(ev.kind)
        if ev.kind == "token":
            first = first or time.time() - t0
            spoken += ev.data
        if ev.kind == "done":
            hands = ev.data["hands"]
    print("\nspoken:", repr(spoken), "| first token s:", round(first, 1), "| total s:", round(time.time() - t0, 1))
    print("B:", repr(hands["B"][:140]), "\nC:", repr(hands["C"][:140]))
    assert spoken.strip() and "Note from" not in spoken and "<b_lane" not in spoken
    assert set(hands) >= {"L", "B", "C"}
    assert "march" in spoken.lower()


def test_a_flag_from_c_reaches_l_while_it_is_still_writing(real):
    """C has written an OBJECT: line; L, reading the same conversation, uses it from its first word.
    Same conversation, with and without C's words in the shared mind (attention and C>L activation on)."""
    from synx import policy, roles

    model, tok = real
    mind = Mind(Engine(model), tok)
    conv = mind.conversation([{"role": "user", "content": "Which month is my launch in? Answer with the month only."}])

    def answer(c_words):
        eng = Engine(model)
        if c_words:
            c = eng.add_hand("C", policy.Ident("p", "C"))
            eng.prefill(c, mind.prompt_ids(conv, roles.C_ROLE))
            eng.forward(c, tok(roles.label("C") + c_words, add_special_tokens=False)["input_ids"])
        l = eng.add_hand("L", policy.Ident("p", "L"))
        lg = eng.prefill(l, mind.prompt_ids(conv, roles.L_ROLE))
        lg = eng.forward(l, tok(roles.label("L"), add_special_tokens=False)["input_ids"])
        out = []
        for _ in range(5):
            t = int(lg.argmax())
            out.append(t)
            lg = eng.forward(l, [t])
        return tok.decode(out)

    flagged, plain = answer("OBJECT: the launch is in April.\n"), answer("")
    print("\nwith C's flag:", repr(flagged), "| without:", repr(plain))
    says_april = lambda t: any(w in t.lower() for w in ("april", "4th", "fourth", "4"))
    assert says_april(flagged) and not says_april(plain)


@pytest.mark.asyncio
async def test_lane_chain_L_to_B_to_R_to_its_first_worker_and_effect_dedup(real, tmp_path):
    """Manual ch. 03-08: L opens a thinking lane, B opens a big R, R starts with one worker, every
    hand is registered with its parent, a duplicate effect is refused. The opening words of L and B are
    seeded (they go through the real engine as written words); everything after them is generated."""
    from synx.store import Store
    model, tok = real
    st = Store(str(tmp_path / "m.db"))
    mind = Mind(Engine(model), tok, persona="alice", store=st)
    tools = [{"type": "function", "function": {"name": "write_file", "parameters": {}}}]
    seed = {"L": 'Looking into it. <b_lane name="files">what must change</b_lane>',
            "B": 'Plan. <assign name="edit">write the file notes.txt</assign>',
            "R": '<tool_call>{"name": "write_file", "arguments": {"path": "notes.txt"}}</tool_call>',
            "r": '<tool_call>{"name": "write_file", "arguments": {"path": "notes.txt"}}</tool_call>'}
    tid = st.new_task("alice", "write notes.txt")
    first = [e async for e in mind.turn([{"role": "user", "content": "Write notes.txt for me."}], tools=tools, l_budget=60,
                                        side_budget=40, with_c=True, max_hands=9, seed=seed, task=tid)]
    kinds = [e.kind for e in first]
    assert "speech_end" in kinds and kinds[-1] == "done"                      # the response ended; lanes carry on
    assert first[-1].data["calls"], "the first call is carried by the response itself (the host executes it)"
    await mind.settle()                                                       # the lanes' own lifecycle runs on
    from types import SimpleNamespace as NS
    ev = [NS(kind=e["kind"], data=e["data"], hand=e["hand"]) for e in st.task("alice", tid)["events"]
          if e["kind"] != "tool_call_delivered"]
    opened = [e.data["opened"] for e in ev if e.kind == "lane"]
    calls = [e for e in ev if e.kind == "tool_call"]
    dups = [e for e in ev if e.kind == "note" and "duplicate" in str(e.data)]
    lanes = {l["lane"].split(".", 2)[-1]: l for l in st.lanes("alice")}
    print("\nopened:", opened, "| calls:", len(calls), "| duplicates refused:", len(dups))
    print("registry:", {k: (v["role"], v["parent"].split(".", 2)[-1], v["status"]) for k, v in lanes.items()})
    assert any(o.startswith("B") for o in opened) and any(o.startswith("R") for o in opened)
    big_r = sum(1 for o in opened if o.startswith("R"))
    assert big_r >= 1 and sum(1 for e in ev if e.kind == "lane" and e.data.get("default")) == 1 * big_r  # every big R starts with exactly one small r
    assert len(calls) == 1 and len(dups) >= 1                                       # one effect, repeats refused
    assert {"L", "B", "C"} <= set(lanes) and all(l["parent"] for k, l in lanes.items() if k not in ("L", "B", "C"))
    assert sum(1 for l in lanes.values() if l["role"] == "r") >= big_r
    # Adaptive Concurrency: every big R's splitting decision is on record with its score and training example
    sd = st.spawn_decisions("alice")
    print("spawn decisions:", [(x["record"]["decision"]["big_r"].split(".", 2)[-1], x["record"]["decision"]["workers"],
                                 round(x["reward"], 1)) for x in sd])
    assert len(sd) == big_r and all(x["record"]["decision"]["initial_workers"] == 1 for x in sd)
    assert len(st.examples("alice")) == big_r


def test_execution_side_never_reads_the_conversation_only_tools_and_its_own_results(real):
    """R and its workers depend on B for what to do: their context holds the tool definitions and tool results, not the
    person's request or history. L, B and C still read the conversation."""
    model, tok = real
    mind = Mind(Engine(model), tok)
    tools = [{"type": "function", "function": {"name": "write_file", "parameters": {"path": "string"}}}]
    msgs = [{"role": "user", "content": "SECRETWORD my launch plan is confidential"},
            {"role": "assistant", "content": "Sure, working on it."},
            {"role": "tool", "content": "wrote notes.txt ok"}]
    ex = mind.execution_conversation(msgs, tools)
    assert "SECRETWORD" not in ex and "confidential" not in ex and "Sure, working" not in ex
    assert "write_file" in ex and "wrote notes.txt ok" in ex
    assert "SECRETWORD" in mind.conversation(msgs)
