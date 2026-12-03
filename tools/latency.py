"""Ch. 14/16: L's responsiveness alone versus inside the whole mind, measured on this hardware (nothing assumed).
Solo reads exactly what L reads (conversation + L's role + its opening words) and generates the same number of
tokens; the shared runs add B, then C, then durable memory with temporal cognition, so each capability's cost shows."""
import asyncio, os, resource, statistics, sys, tempfile, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from synx import policy, roles
from synx.engine import Engine
from synx.runtime import Mind
from synx.store import Store

path = os.environ.get("SYNX_MODEL", "/home/claude/realtest/model")
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
msgs = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
N = 40


def solo():
    mind = Mind(Engine(model), tok, persona="p")
    eng = mind.engine
    h = eng.add_hand("L", policy.Ident("p", "L"))
    t0 = time.perf_counter(); stamps = []
    ids = mind.prompt_ids(mind.conversation(msgs), roles.L_ROLE)
    nxt = int(eng.prefill(h, ids).argmax())
    op = tok(roles.label("L"), add_special_tokens=False)["input_ids"]
    eng.forward(h, op[:-1]); eng.forward(h, op[-1:])
    nxt = int(eng.forward(h, [nxt]).argmax())
    for _ in range(N):
        stamps.append(time.perf_counter() - t0)
        nxt = int(eng.forward(h, [nxt]).argmax())
    return stamps


async def shared(with_b, with_c, store=None):
    mind = Mind(Engine(model), tok, persona="p", store=store)
    t0 = time.perf_counter(); stamps = []
    async for ev in mind.turn(msgs, l_budget=N + 8, side_budget=N, with_c=with_c, with_b=with_b):
        if ev.kind == "token":
            stamps.append(time.perf_counter() - t0)
    return stamps


def report(name, s):
    gaps = [b - a for a, b in zip(s, s[1:])]
    print(f"{name:34s} TTFT {s[0]:5.2f}s | inter-token median {statistics.median(gaps)*1000:5.0f} ms "
          f"p90 {sorted(gaps)[int(len(gaps)*.9)]*1000:5.0f} ms | total {s[-1]:5.2f}s | tokens {len(s)}")


solo(); report("L alone (same prompt)", solo())
report("L with B", asyncio.run(shared(True, False)))
report("L with B and C", asyncio.run(shared(True, True)))
db = Store(os.path.join(tempfile.mkdtemp(), "m.db"))
for i in range(300):  # a long relationship: memory must not slow the reply down
    db.remember("p", "semantic", f"fact number {i} about the sky, music and travel plans", subject="s")
    db.note_interaction("p", session=f"s{i}")
asyncio.run(shared(True, True, db))
report("L with B, C, memory+time (300)", asyncio.run(shared(True, True, db)))
print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB")
