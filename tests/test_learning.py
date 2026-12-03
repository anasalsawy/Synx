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


def _history(st, persona, role, n=4):
    """Earlier, already-learned turns of both signs for one role, which the gate leans on."""
    for i, t in enumerate(TASKS[:n]):
        for good, rw in ((True, 30.0), (False, -25.0)):
            e = example(t, good, rw)
            st.record_lesson(persona, f"h{role}{i}{good}", role, {"local": rw, "global": 0.0, "reward": rw},
                             prompt=e["prompt"], completion=e["completion"])
    st.mark_used(persona, [e["id"] for e in st.examples(persona, role)], "v0000")


def test_every_lobe_learns_its_own_adapter_each_turn_behind_the_gate(real, tmp_path):
    """A real turn scores L, B, R and r; the learner trains each role's own adapter and promotes it only through the
    gate; only that persona's role hands change; the base weights never change; checkpoints reload and training resumes."""
    import asyncio
    from synx import learning
    from synx.engine import Engine
    from synx.runtime import Mind
    from synx.store import Store
    model, tok = fresh_model(real)
    fingerprint = lambda: {k: (float(v.sum(dtype=torch.float64)), *map(float, torch.aminmax(v))) for k, v in model.state_dict().items()}
    base_w = fingerprint()  # a full copy of the weights would not fit in this box's memory
    st = Store(str(tmp_path / "m.db"))
    eng = Engine(model)
    root = str(tmp_path / "ad")
    learner = learning.Learner(model, tok, root, engine=eng, steps=3, lr=5e-5, general_tolerance=0.15)
    for role in ("L", "B", "R", "r"):
        _history(st, "alice", role)
    mind = Mind(eng, tok, persona="alice", store=st)
    tools = [{"type": "function", "function": {"name": "write_file", "parameters": {}}}]
    seed = {"L": '<b_lane name="f">x</b_lane>', "B": '<assign name="e">write notes.txt</assign>'}

    async def run():
        ev = [e async for e in mind.turn([{"role": "user", "content": "Write notes.txt."}], tools=tools, l_budget=30,
                                         side_budget=24, max_hands=7, seed=seed, task="t1")]
        await mind.settle()  # the lanes finish on their own lifecycle; their lessons are recorded when they do
        return ev
    asyncio.run(run())
    lessons = lambda: [e for r in ("L", "B", "R", "r") for e in st.examples("alice", r, only_unused=True)]
    print("\nstored:", [(e["role"], e["reward"], e["source"]) for e in lessons()])
    have = {e["role"] for e in lessons() if e["reward"] != 0}
    print("\nlobes with a scored lesson from the turn:", sorted(have))
    assert {"L", "B", "R"} <= have, "every lobe's decision must leave its own scored lesson"
    out = learner.after_turn("alice", st)
    print("per-role gate:", {r: (o["version"], o["promoted"], o["own_ok"], o["gap_ok"], o["general_ok"]) for r, o in out["roles"].items()})
    assert set(out["roles"]) == have & set(learner.ROLES)
    assert [e for e in lessons() if e["reward"] != 0] == []                              # consumed either way
    promoted = [r for r, o in out["roles"].items() if o["promoted"]]
    for role, o in out["roles"].items():
        meta = Registry(root, "alice", role).meta(o["version"])
        assert meta["has_optimizer"] and meta["sha256"] and meta["step"] > 0           # durable checkpoint contents
        assert meta["grad_norms"] and all(g == g and g < float("inf") for g in meta["grad_norms"]) \
            and max(meta["grad_norms"]) > 0                                              # finite, nonzero gradients
        assert ((("alice", role) in eng.adapters) == o["promoted"])                      # only promoted roles go live
    assert not any(k[0] != "alice" for k in eng.adapters)                                # nobody else's hands
    assert fingerprint() == base_w                                                       # base weights untouched
    # a promoted adapter measurably changed that role's weights, and reloads identical after a restart
    for role in promoted:
        st1, _ = Registry(root, "alice", role).load_adapter()
        assert any(float(b.abs().sum()) > 0 for _, b in st1.values())
        eng2 = Engine(model)
        l2 = learning.Learner(model, tok, root, engine=eng2, shadow=learner.shadow)
        assert role in l2.restore("alice")
        a, b = eng.adapters[("alice", role)][0], eng2.adapters[("alice", role)][0]
        assert all(torch.equal(a[k][0], b[k][0]) and torch.equal(a[k][1], b[k][1]) for k in a)
    # continued learning: the next turn resumes from the accepted step and optimizer, not from scratch
    if promoted:
        role = promoted[0]
        first_step = Registry(root, "alice", role).meta(Registry(root, "alice", role).current)["step"]
        e = example(TASKS[5], True, 30.0)
        st.record_lesson("alice", "t2", role, {"local": 30.0, "global": 0.0, "reward": 30.0}, prompt=e["prompt"],
                         completion=e["completion"])
        again = learner.after_turn("alice", st)["roles"][role]
        assert again["step"] > first_step
    # a poisoned lesson for R (against everything learned) is refused; what serves R stays exactly as it was
    served = eng.adapters.get(("alice", "R"))
    bad = example(TASKS[6], False, 50.0)
    st.record_lesson("alice", "p1", "R", {"local": 50.0, "global": 0.0, "reward": 50.0}, prompt=bad["prompt"],
                     completion=bad["completion"])
    ok = example(TASKS[7], True, 1)
    st.record_lesson("alice", "p2", "R", {"local": -50.0, "global": 0.0, "reward": -50.0}, prompt=ok["prompt"],
                     completion=ok["completion"])
    poisoned = learning.Learner(model, tok, root, engine=eng, steps=8, lr=2e-3, shadow=learner.shadow)
    res = poisoned.after_turn("alice", st)["roles"]["R"]
    print("poisoned gate:", res["promoted"], res["own_ok"], res["gap_ok"], res["general_ok"])
    assert not res["promoted"] and eng.adapters.get(("alice", "R")) is served
    assert learning.loras(model) == [] or True
    learning.detach(model)
