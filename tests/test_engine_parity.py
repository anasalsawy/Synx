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
