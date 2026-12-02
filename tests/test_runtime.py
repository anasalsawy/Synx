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
