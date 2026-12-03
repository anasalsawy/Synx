import torch

from synx import policy
from synx.engine import Engine


def chat(tok, system, user):
    return tok(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
               "<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]


def test_a_lone_hand_equals_the_stock_model(real):
    """With no peer there is nothing to share: the engine must reproduce the model exactly."""
    model, tok = real
    ids = chat(tok, "You answer briefly.", "What is the capital of France?")
    eng = Engine(model)
    hand = eng.add_hand("L", policy.Ident("p", "L"))
    logits = eng.prefill(hand, ids)
    stock = model(input_ids=torch.tensor([ids])).logits[0, -1]
    assert torch.allclose(logits, stock, atol=1e-3, rtol=1e-3)
    mine, ref = [], list(ids)
    for _ in range(6):
        t = int(logits.argmax())
        mine.append(t)
        logits = eng.forward(hand, [t])
        ref.append(int(model(input_ids=torch.tensor([ref])).logits[0, -1].argmax()))
    assert mine == ref[len(ids):]


def test_batched_step_equals_stepping_alone_and_with_peers(real):
    """forward_batch must give each hand what forward gives it, reading peers as they stood at the step's start."""
    import torch
    from synx import policy
    from synx.engine import Engine
    model, tok = real
    ids = lambda t: tok(t, add_special_tokens=False)["input_ids"]

    def build():
        e = Engine(model)
        a = e.add_hand("A", policy.Ident("p", "L"))
        b = e.add_hand("B", policy.Ident("p", "B"))
        c = e.add_hand("X", policy.Ident("other", "L"))
        for h, t in ((a, "You are L. Say hi."), (b, "You are B. Plan."), (c, "Another persona entirely.")):
            e.prefill(h, ids(t))
        e.forward(a, ids("Note from L: the code word is mango."))
        e.forward(b, ids("Note from B: check the plan."))
        return e, a, b, c

    e1, a1, b1, c1 = build()
    batched = e1.forward_batch([a1, b1, c1], ids(" a")[:1] * 0 + [ids(" the")[0], ids(" we")[0], ids(" no")[0]])
    e2, a2, b2, c2 = build()
    # sequential, but each reading peers as they stood before the step: A first (B still old), then C; B last
    ref_a = e2.forward(a2, [ids(" the")[0]])
    ref_c = e2.forward(c2, [ids(" no")[0]])
    # B in sequence would see A's new word; rebuild so B also sees the old state
    e3, a3, b3, c3 = build()
    ref_b = e3.forward(b3, [ids(" we")[0]])
    assert torch.allclose(batched[0], ref_a, atol=1e-3) and torch.allclose(batched[2], ref_c, atol=1e-3)
    assert torch.allclose(batched[1], ref_b, atol=1e-3)
    assert batched[0].argmax() == ref_a.argmax() and batched[1].argmax() == ref_b.argmax()


def test_role_adapters_reach_only_their_persona_and_role_and_batch_equals_single(real):
    """Ch. 12: an adapter belongs to one persona's one role. Other personas' hands are
    bit-identical to having no adapter at all; a batched step equals a single step with the adapter on."""
    import copy
    import torch
    from synx import learning, policy
    from synx.engine import Engine
    model, tok = real
    ids = tok("You are a helper. Say hi.", add_special_tokens=False)["input_ids"]
    memo = {id(t): t for t in list(model.parameters()) + list(model.buffers())}
    shadow = copy.deepcopy(model, memo)
    learning.attach(shadow, rank=4, alpha=8.0)
    for m in learning.loras(shadow):
        m.B.data.normal_(0, 0.05)          # a non-trivial adapter (as after training)
    st = learning.state(shadow)

    def run(adapter):
        e = Engine(model)
        if adapter:
            e.set_adapter("alice", "L", st, {"rank": 4, "alpha": 8.0})
        hs = [e.add_hand(n, policy.Ident(p, l)) for n, p, l in (("aL", "alice", "L"), ("aB", "alice", "B"), ("bL", "bob", "L"))]
        for h in hs:
            e.prefill(h, ids)
        batch = e.forward_batch(hs, [ids[0]] * 3)
        e2 = Engine(model)
        if adapter:
            e2.set_adapter("alice", "L", st, {"rank": 4, "alpha": 8.0})
        h2 = e2.add_hand("aL", policy.Ident("alice", "L"))
        e2.prefill(h2, ids)
        single = e2.forward(h2, [ids[0]])
        return batch, single

    (ba, sa), (b0, s0) = run(True), run(False)
    assert not torch.allclose(ba[0], b0[0], atol=1e-4)           # alice's L is changed by her L adapter
    assert torch.equal(ba[2], b0[2])                             # another persona's L is exactly as without it
    # her B has no adapter of its own; it can differ only because it reads her adapted L through shared attention
    assert torch.allclose(ba[0], sa, atol=1e-3)                 # batched step equals single step with the adapter
