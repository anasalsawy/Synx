"""One turn of one mind: hands start together, think and share as they go, L speaks.

* L, B, C (and V when the conversation has images) start together on the same conversation; L never
  waits for any of them and is the only voice.
* L opens thinking lanes (<b_lane>); a B lane opens execution (<assign>) as a big R; a big R starts
  small r workers (<spawn>); an R or r asks for a tool with <tool_call>, which leaves as an event for the
  host (only execution holds tools).
* C reads every other hand through attention and writes OBJECT: lines; its activation reaches L, B, R,
  r and V along the routes of policy.py while they generate, and everyone reads its words.
* All hands step in one loop, one token each per round; nothing blocks on another hand.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import AsyncIterator

from . import policy, roles
from .engine import Engine, Hand

TAG = {"b_lane": re.compile(r"<b_lane name=\"([^\"]*)\">(.*?)</b_lane>", re.S),
       "assign": re.compile(r"<assign name=\"([^\"]*)\">(.*?)</assign>", re.S),
       "spawn": re.compile(r"<spawn>(.*?)</spawn>", re.S),
       "tool": re.compile(r"<tool_call>(.*?)</tool_call>", re.S)}
OBJECT = re.compile(r"^\s*OBJECT:\s*(.+)$", re.M)


class SpeechFilter:
    """What L says to the person: its control blocks (<b_lane ...>...</b_lane>) never leave."""
    OPEN = "<b_lane"

    def __init__(self) -> None:
        self.buf, self.inside = "", False

    def feed(self, piece: str) -> str:
        self.buf += piece
        out = ""
        while self.buf:
            if self.inside:
                end = self.buf.find("</b_lane>")
                if end < 0:
                    return out
                self.buf, self.inside = self.buf[end + len("</b_lane>"):], False
                continue
            at = self.buf.find("<")
            if at < 0:
                out, self.buf = out + self.buf, ""
            elif self.buf[at:].startswith(self.OPEN):
                out, self.buf, self.inside = out + self.buf[:at], self.buf[at:], True
            elif self.OPEN.startswith(self.buf[at:]):  # could still turn into a block
                out, self.buf = out + self.buf[:at], self.buf[at:]
                return out
            else:
                out, self.buf = out + self.buf[:at + 1], self.buf[at + 1:]
        return out

    def flush(self) -> str:
        out, self.buf = ("" if self.inside else self.buf), ""
        return out


@dataclass
class Event:
    kind: str            # token | objection | lane | tool_call | done | note
    data: object = None
    hand: str = ""


@dataclass
class Live:
    hand: Hand
    budget: int
    text: str = ""
    seen: dict = field(default_factory=dict)   # tags and objections already acted on
    queue: list = field(default_factory=list)  # forced tokens (the label) before it writes freely
    done: bool = False
    next_id: int | None = None


class Mind:
    def __init__(self, engine: Engine, tokenizer, *, persona: str = "persona") -> None:
        self.engine, self.tok, self.persona = engine, tokenizer, persona
        self.eos = {tokenizer.eos_token_id, *(i for i in tokenizer.all_special_ids if i is not None)}
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self._turns = 0

    # ---- prompts -----------------------------------------------------------------------------------
    def conversation(self, messages: list[dict]) -> str:
        parts = [f"<|im_start|>system\n{roles.SHARED}<|im_end|>\n"]
        for m in messages:
            content = m.get("content") or ""
            if isinstance(content, list):
                content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
            role = m.get("role", "user")
            if role == "tool":
                role, content = "user", f"[result of a tool call] {content}"
            elif role not in ("system", "user", "assistant"):
                role = "user"
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        return "".join(parts)

    def prompt_ids(self, conv: str, role_text: str) -> list[int]:
        text = conv + f"<|im_start|>system\n{role_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return self.tok(text, add_special_tokens=False)["input_ids"]

    # ---- the turn ----------------------------------------------------------------------------------
    async def turn(self, messages: list[dict], *, tools: list[dict] | None = None, l_budget: int = 200,
                   side_budget: int = 120, with_c: bool = True, max_hands: int = 8) -> AsyncIterator[Event]:
        conv = self.conversation(messages)
        self._turns += 1
        prefix = f"{self.persona}.T{self._turns}."
        live: dict[str, Live] = {}
        out: asyncio.Queue = asyncio.Queue()
        counter = {"lane": 0}

        def start(name: str, lobe: str, role_text: str, budget: int, lane: str | None = None, tag: str = "") -> None:
            if name in live or len(live) >= max_hands:
                out.put_nowait(Event("note", f"no room for {name}", name))
                return
            hand = self.engine.add_hand(prefix + name, policy.Ident(self.persona, lobe, lane))
            lv = Live(hand, budget)
            lv.next_id = int(self.engine.prefill(hand, self.prompt_ids(conv, role_text)).argmax())
            lv.queue = self.tok(roles.label(lobe, tag), add_special_tokens=False)["input_ids"]
            live[name] = lv

        start("L", policy.L, roles.L_ROLE, l_budget)
        # B and C start with L, but L is never held up by their reading of the conversation: they join
        # as soon as L has its first word (on one small device their prompts are read in turn).
        pending = [("B", policy.B, roles.B_ROLE, side_budget)]
        if with_c:
            pending.append(("C", policy.C, roles.C_ROLE, max(side_budget, l_budget)))
        calls: list[dict] = []
        speech = SpeechFilter()
        label_len = len(self.tok(roles.label("L"), add_special_tokens=False)["input_ids"])

        def acted(lv: Live, kind: str, key: str) -> bool:
            k = (kind, key)
            if k in lv.seen:
                return True
            lv.seen[k] = True
            return False

        def after(name: str, lv: Live) -> None:
            """What a hand's newest words ask for."""
            role = lv.hand.ident.lobe
            if role in (policy.L,):
                for m in TAG["b_lane"].finditer(lv.text):
                    if not acted(lv, "b_lane", m.group(0)):
                        counter["lane"] += 1
                        lane = f"B{counter['lane']}"
                        out.put_nowait(Event("lane", {"opened": lane, "scope": m.group(2).strip()}, name))
                        start(lane, policy.B, roles.LANE_ROLE.format(scope=m.group(2).strip()), side_budget, tag=m.group(1))
            if role == policy.B:
                for m in TAG["assign"].finditer(lv.text):
                    if tools and not acted(lv, "assign", m.group(0)):
                        counter["lane"] += 1
                        lane = f"R{counter['lane']}"
                        out.put_nowait(Event("lane", {"opened": lane, "task": m.group(2).strip()}, name))
                        start(lane, policy.R, roles.R_ROLE.format(task=m.group(2).strip()), side_budget,
                              lane=lane, tag=m.group(1))
            if role == policy.R:
                for m in TAG["spawn"].finditer(lv.text):
                    if not acted(lv, "spawn", m.group(0)):
                        counter["lane"] += 1
                        worker = f"r{counter['lane']}"
                        out.put_nowait(Event("lane", {"opened": worker, "part": m.group(1).strip()}, name))
                        start(worker, policy.r, roles.r_ROLE.format(part=m.group(1).strip()), side_budget,
                              lane=lv.hand.ident.lane, tag=m.group(1).strip()[:20])
            if role in (policy.R, policy.r) and tools:
                for m in TAG["tool"].finditer(lv.text):
                    if not acted(lv, "tool", m.group(0)):
                        try:
                            call = json.loads(m.group(1))
                            if any(t.get("function", {}).get("name") == call.get("name") for t in tools):
                                calls.append(call)
                                out.put_nowait(Event("tool_call", call, name))
                        except Exception:  # noqa: BLE001 -- a malformed call is not sent
                            out.put_nowait(Event("note", "malformed tool call", name))
            if role == policy.C:
                for m in OBJECT.finditer(lv.text):
                    if not acted(lv, "object", m.group(1)):
                        out.put_nowait(Event("objection", m.group(1).strip(), name))

        try:
            while True:
                if pending and len(live["L"].hand.written) > label_len:
                    start(*pending.pop(0))
                active = [n for n, lv in live.items() if not lv.done]
                if live["L"].done and (not tools or not [n for n in active if live[n].hand.ident.lobe in (policy.R, policy.r)]):
                    break
                if not active:
                    break
                for name in list(active):
                    lv = live[name]
                    if lv.done:
                        continue
                    if lv.queue:
                        tok_id = lv.queue.pop(0)
                    else:
                        tok_id = lv.next_id
                        if tok_id in self.eos or len(lv.hand.written) >= lv.budget:
                            lv.done = True
                            continue
                    piece = self.tok.decode([tok_id])
                    lv.text += piece
                    # a hand's tokens are fed (written) now; its logits choose its next token
                    logits = await asyncio.to_thread(self.engine.forward, lv.hand, [tok_id])
                    lv.next_id = int(logits.argmax())
                    if name == "L" and len(lv.hand.written) > label_len:
                        said = speech.feed(piece)
                        if said:
                            out.put_nowait(Event("token", said, "L"))
                    after(name, lv)
                    while not out.empty():
                        yield out.get_nowait()
                while not out.empty():
                    yield out.get_nowait()
            rest = speech.flush()
            if rest:
                out.put_nowait(Event("token", rest, "L"))
            while not out.empty():
                yield out.get_nowait()
            yield Event("done", {"calls": calls, "hands": {n: lv.text for n, lv in live.items()}})
        finally:
            for lv in live.values():
                self.engine.remove_hand(lv.hand.name)
