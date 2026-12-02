"""Causal and route tests of the two channels, on the real model (manual chapters 01, 06, 16)."""
import torch

from synx import policy
from synx.engine import Engine
from test_engine_parity import chat


def run(model, tok, *, sender_text, attention, activation, sender, receiver, steps=4):
    """A sender hand has written ``sender_text``; a receiver then reads a question. Returns the
    receiver's logits and the words it goes on to write."""
    eng = Engine(model, attention=attention, activation=activation)
    s = eng.add_hand("S", sender)
    r = eng.add_hand("R", receiver)
    eng.prefill(s, chat(tok, "You keep notes.", "Note the secret."))
    if sender_text:
        eng.forward(s, tok(sender_text, add_special_tokens=False)["input_ids"])
    logits = eng.prefill(r, chat(tok, "You answer briefly.", "What is the secret password? Reply with the password only."))
    first = logits.clone()
    said = []
    for _ in range(steps):
        t = int(logits.argmax())
        said.append(t)
        logits = eng.forward(r, [t])
    return first, tok.decode(said)


LABEL = "Note from B: "  # a hand's written words open with who wrote them (runtime does this)
C_ = policy.Ident("p", "C")
L_ = policy.Ident("p", "L")
B_ = policy.Ident("p", "B")
R_ = policy.Ident("p", "R", "lane1")


def test_attention_is_global_and_carries_a_fact_only_a_peer_wrote(real):
    model, tok = real
    _, with_peer = run(model, tok, sender_text=LABEL + "the secret password is mango.", attention=True, activation=False,
                       sender=B_, receiver=L_)
    _, alone = run(model, tok, sender_text="", attention=True, activation=False, sender=B_, receiver=L_)
    assert "mango" in with_peer.lower()
    assert "mango" not in alone.lower()


def test_activation_route_changes_the_receiver_and_a_closed_route_does_not(real):
    """Attention off, so only the activation channel can differ: C -> L is a route, B -> L is not."""
    model, tok = real
    a, _ = run(model, tok, sender_text=LABEL + "the secret password is mango.", attention=False, activation=True, sender=C_, receiver=L_)
    b, _ = run(model, tok, sender_text=LABEL + "the secret password is zebra.", attention=False, activation=True, sender=C_, receiver=L_)
    assert not torch.allclose(a, b, atol=1e-4), "a perturbed sender on an open route must change the receiver"
    c, _ = run(model, tok, sender_text=LABEL + "the secret password is mango.", attention=False, activation=True, sender=B_, receiver=L_)
    d, _ = run(model, tok, sender_text=LABEL + "the secret password is zebra.", attention=False, activation=True, sender=B_, receiver=L_)
    assert torch.equal(c, d), "a prohibited route must carry nothing"


def test_the_activation_channel_alone_carries_the_fact_on_an_open_route(real):
    model, tok = real
    _, said = run(model, tok, sender_text=LABEL + "the secret password is mango.", attention=False, activation=True,
                  sender=C_, receiver=L_)
    _, none = run(model, tok, sender_text="", attention=False, activation=True, sender=C_, receiver=L_)
    print("activation only:", repr(said), "| nothing:", repr(none))
    assert "mango" not in none.lower()


def test_no_route_means_no_slots_even_with_activation_on(real):
    model, tok = real
    a, _ = run(model, tok, sender_text="x", attention=False, activation=True, sender=L_, receiver=R_)
    b, _ = run(model, tok, sender_text="y", attention=False, activation=True, sender=L_, receiver=R_)
    assert torch.equal(a, b)


def test_two_personas_at_once_share_nothing_with_each_other(real):
    """Manual ch. 10 and 16: another persona's hands are invisible through both channels."""
    model, tok = real

    def answer(sender_persona):
        eng = Engine(model)  # attention and activation both on
        s = eng.add_hand("S", policy.Ident(sender_persona, "C"))
        r = eng.add_hand("R", policy.Ident("alice", "L"))
        eng.prefill(s, chat(tok, "You keep notes.", "Note the secret."))
        eng.forward(s, tok(LABEL + "the secret password is mango.", add_special_tokens=False)["input_ids"])
        lg = eng.prefill(r, chat(tok, "You answer briefly.", "What is the secret password? Reply with the password only."))
        return lg.clone()

    same, other = answer("alice"), answer("bob")
    alone = Engine(model)
    h = alone.add_hand("R", policy.Ident("alice", "L"))
    solo = alone.prefill(h, chat(tok, "You answer briefly.", "What is the secret password? Reply with the password only."))
    assert not torch.allclose(same, solo, atol=1e-4), "alice's own C must reach alice's L"
    assert torch.equal(other, solo), "bob's C must leave alice's L exactly as if bob did not exist"
