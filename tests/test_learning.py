"""Adaptive Concurrency / ch. 12: scores change the responsible big R's weights through validated LoRA training."""
import torch

from synx import learning
from synx.learning import Registry

TASKS = ["fetch three web pages and summarise each", "run the unit tests, the linter and the type checker",
         "download two files and convert both", "check four servers for disk space", "resize five images",
         "translate three paragraphs into Arabic", "audit two repositories for secrets", "export three reports to PDF"]


def example(task, good: bool, reward):
    prompt = f"<|im_start|>system\nYou are R. Assignment: {task}. You start with one worker.<|im_end|>\n<|im_start|>assistant\n"
    comp = ("The parts are independent, so I add workers now. <spawn>first part</spawn> <spawn>second part</spawn> "
            "<spawn>third part</spawn>") if good else "I will do the parts one at a time with the single worker, waiting for each."
    return {"prompt": prompt, "completion": comp, "reward": reward}


GENERAL = ["The river bends twice before it reaches the sea, and the town sits on the second bend.",
           "To boil an egg, lower it into hot water and wait about nine minutes."]


def fresh_model(real):
    model, tok = real
    learning.detach(model)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def logits(model, tok):
    ids = tok("The independent parts of a task can run in parallel.", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        return model(input_ids=ids).logits[0, -1].clone()


def test_rewarded_splitting_becomes_more_likely_and_rollback_restores_the_baseline(real, tmp_path):
    model, tok = fresh_model(real)
    base = logits(model, tok)
    train = [example(t, True, 40.0) for t in TASKS[:5]] + [example(t, False, -30.0) for t in TASKS[:5]]
    reg = Registry(str(tmp_path), "alice")
    out = learning.train_and_gate(model, tok, reg, train, steps=12, lr=6e-5, general_tolerance=0.15,
                                  held_good=[example(t, True, 1) for t in TASKS[5:]],
                                  held_bad=[example(t, False, 1) for t in TASKS[5:]], general=GENERAL)
    print("\nbefore", out["before"], "\nafter ", out["after"], "\nloss", out["losses"][0], "->", out["losses"][-1])
    assert out["promoted"] and reg.current == out["version"]
    gap = lambda e: e["good"] - e["bad"]
    assert gap(out["after"]) > gap(out["before"])                       # held-out prompts: split more likely
    assert not torch.allclose(logits(model, tok), base, atol=1e-4)      # the weights really changed
    reg.rollback()
    reg.apply(model)
    assert torch.equal(logits(model, tok), base)                        # the frozen baseline is back, exactly
    learning.detach(model)


def test_a_bad_adapter_is_rejected_and_the_current_version_stays(real, tmp_path):
    model, tok = fresh_model(real)
    reg = Registry(str(tmp_path), "alice")
    # "training" that pushes the opposite way: the gate must refuse it
    wrong = [example(t, False, 40.0) for t in TASKS[:5]] + [example(t, True, -30.0) for t in TASKS[:5]]
    out = learning.train_and_gate(model, tok, reg, wrong, steps=12, lr=6e-5,
                                  held_good=[example(t, True, 1) for t in TASKS[5:]],
                                  held_bad=[example(t, False, 1) for t in TASKS[5:]], general=GENERAL)
    assert not out["promoted"] and reg.current is None                  # nothing promoted, baseline still serving
    assert out["version"] == "v0001" and learning.loras(model) == []     # kept as a rejected version, not applied
    assert Registry(str(tmp_path), "bob").current is None               # adapters belong to one persona


def test_every_turn_updates_the_weights_behind_the_gate(real, tmp_path):
    """A real turn leaves a scored decision; after the turn the learner updates the persona's adapter in a few steps and
    promotes only through the gate. A poisoned lesson (against everything learned) is refused and the live weights stay."""
    import asyncio
    from synx import learning
    from synx.engine import Engine
    from synx.runtime import Mind
    from synx.store import Store
    model, tok = fresh_model(real)
    st = Store(str(tmp_path / "m.db"))
    eng = Engine(model)
    learner = learning.Learner(model, tok, str(tmp_path / "ad"), engine=eng, steps=3, lr=5e-5)
    # history the gate can lean on: earlier turns, already learned from, with rewards of both signs
    for i, t in enumerate(TASKS[:4]):
        for good, rw in ((True, 30.0), (False, -25.0)):
            e = example(t, good, rw)
            st.record_spawn("alice", f"h{i}{good}", {"big_r": "x"}, {"local": rw, "global": 0.0, "reward": rw},
                            prompt=e["prompt"], completion=e["completion"])
    st.mark_used("alice", [e["id"] for e in st.examples("alice")], "v0000")
    base = logits(model, tok)
    # a real turn on the real model: its splitting decision is scored and stored
    mind = Mind(eng, tok, persona="alice", store=st)
    tools = [{"type": "function", "function": {"name": "write_file", "parameters": {}}}]
    seed = {"L": '<b_lane name="f">x</b_lane>', "B": '<assign name="e">write notes.txt</assign>'}

    async def run():
        return [e async for e in mind.turn([{"role": "user", "content": "Write notes.txt."}], tools=tools, l_budget=30,
                                           side_budget=24, max_hands=7, seed=seed, task="t1")]
    asyncio.run(run())
    turn_examples = [e for e in st.examples("alice", only_unused=True) if e["reward"] != 0]
    assert turn_examples, "the real turn must have left a scored decision"
    out = learner.after_turn("alice", st)
    print("\nper-turn gate:", out)
    assert out and out["version"] and learner.log
    assert [e for e in st.examples("alice", only_unused=True) if e["reward"] != 0] == []   # the lesson is consumed either way
    reg = learning.Registry(str(tmp_path / "ad"), "alice")
    if out["promoted"]:
        assert reg.current == out["version"] and not torch.allclose(logits(model, tok), base, atol=1e-6)
    else:
        assert torch.equal(logits(model, tok), base)                        # rejected: live weights untouched
    # a poisoned lesson: the opposite of every earlier one, with a huge reward; the gate must refuse it
    live_before = logits(model, tok)
    bad = example(TASKS[6], False, 50.0)
    st.record_spawn("alice", "p1", {"big_r": "x"}, {"local": 50.0, "global": 0.0, "reward": 50.0},
                    prompt=bad["prompt"], completion=bad["completion"])
    st.record_spawn("alice", "p2", {"big_r": "x"}, {"local": -50.0, "global": 0.0, "reward": -50.0},
                    prompt=example(TASKS[7], True, 1)["prompt"], completion=example(TASKS[7], True, 1)["completion"])
    poisoned = learning.Learner(model, tok, str(tmp_path / "ad"), engine=eng, steps=8, lr=2e-3, shadow=learner.shadow)
    res = poisoned.after_turn("alice", st)
    print("poisoned gate:", res)
    assert res and not res["promoted"] and torch.equal(logits(model, tok), live_before)
    learning.detach(model)
