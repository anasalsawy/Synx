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
