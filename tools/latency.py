"""Ch. 14/16: L's time-to-first-token and inter-token latency, alone versus with B and C beside it.
Prints what it measured on this hardware; nothing is assumed."""
import asyncio, os, statistics, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from synx import policy
from synx.engine import Engine
from synx.runtime import Mind

path = os.environ.get("SYNX_MODEL", "/home/claude/realtest/model")
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()
msgs = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
N = 40


def solo():
    mind = Mind(Engine(model), tok, persona="p")
    eng = mind.engine
    h = eng.add_hand("L", policy.Ident("p", "L"))
    ids = mind.prompt_ids(mind.conversation(msgs), "You are L. Answer briefly.")
    t0 = time.perf_counter(); stamps = []
    nxt = int(eng.prefill(h, ids).argmax())
    for _ in range(N):
        stamps.append(time.perf_counter() - t0)
        nxt = int(eng.forward(h, [nxt]).argmax())
    return stamps


async def shared(with_c):
    mind = Mind(Engine(model), tok, persona="p")
    t0 = time.perf_counter(); stamps = []
    async for ev in mind.turn(msgs, l_budget=N, side_budget=N, with_c=with_c):
        if ev.kind == "token":
            stamps.append(time.perf_counter() - t0)
    return stamps


def report(name, s):
    gaps = [b - a for a, b in zip(s, s[1:])]
    print(f"{name:28s} TTFT {s[0]:6.2f}s | inter-token median {statistics.median(gaps)*1000:6.0f} ms "
          f"p90 {sorted(gaps)[int(len(gaps)*.9)]*1000:6.0f} ms | tokens {len(s)}")


solo(); report("L alone", solo())
report("L with B (no C)", asyncio.run(shared(False)))
report("L with B and C", asyncio.run(shared(True)))
