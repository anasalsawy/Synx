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
from . import scoring
from .store import Store

TAG = {"b_lane": re.compile(r"<b_lane name=\"([^\"]*)\">(.*?)</b_lane>", re.S),
       "assign": re.compile(r"<assign name=\"([^\"]*)\">(.*?)</assign>", re.S),
       "spawn": re.compile(r"<spawn>(.*?)</spawn>", re.S),
       "tool": re.compile(r"<tool_call>(.*?)</tool_call>", re.S)}
OBJECT = re.compile(r"^\s*OBJECT:\s*(.+)$", re.M)


# Adaptive Concurrency manual: every assignment starts with ONE small r; the big R adds workers itself, when
# independent work can finish faster, with no fixed count and no waiting. C objects to missed or wasteful
# splitting and the result is scored (scoring.py) and trains the responsible big R.
DEFAULT_WORKERS = 1
DEFAULT_PARTS = ("carry out the assignment",)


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
    steps: list = field(default_factory=list)   # the rounds in which this hand wrote a token
    role_text: str = ""


class Mind:
    def __init__(self, engine: Engine, tokenizer, *, persona: str = "persona", store=None) -> None:
        self.engine, self.tok, self.persona, self.store = engine, tokenizer, persona, store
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

    def _record_splits(self, st, task, live, objections, max_hands, limited, conv) -> None:
        """Each big R is accountable for how many small r it ran: keep the decision, its score and the training
        example (Adaptive Concurrency manual). The correctness of the result arrives later and rescores it."""
        under = [o for o in objections if re.search(r"parallel|independent|one at a time|serial|sequential|missed", o, re.I)]
        over = [o for o in objections if re.search(r"unnecessary|idle|nothing useful|wasteful|too many", o, re.I)]
        label_len = len(self.tok(roles.label("r"), add_special_tokens=False)["input_ids"])
        for rname, rlv in live.items():
            if rlv.hand.ident.lobe != policy.R:
                continue
            lane = rlv.hand.ident.lane
            ws = [lv for lv in live.values() if lv.hand.ident.lobe == policy.r and lv.hand.ident.lane == lane]
            useful = [lv for lv in ws if lv.seen or len(lv.hand.written) > label_len + 8]
            rounds: dict[int, int] = {}
            for lv in ws:
                for r in lv.steps:
                    rounds[r] = rounds.get(r, 0) + 1
            overlap = (sum(1 for n in rounds.values() if n > 1) / len(rounds)) if rounds else 0.0
            d = scoring.SpawnDecision(
                big_r=self.persona + "." + rname, initial_workers=1, workers=len(ws), useful_workers=len(useful),
                feasible_parallel=max(len(ws), 1) + (1 if under else 0) - (1 if over and len(ws) > 1 else 0),
                overlap=overlap, capacity=max_hands, capacity_limited=bool(limited),
                completion_steps=(max((max(lv.steps) for lv in ws if lv.steps), default=0)
                                  - min((min(lv.steps) for lv in ws if lv.steps), default=0)),
                objections=under + over)
            sc = scoring.score(d, correct=None)  # no independent outcome yet: no correctness credit
            st.record_spawn(self.persona, task, {"big_r": d.big_r}, sc, prompt=rlv.role_text[:1500] + "\n" + conv[-800:],
                            completion=rlv.text)

    @staticmethod
    def _blamed(objection: str) -> set[str]:
        """The lobes an objection of C is about, by what it names; an objection naming none is charged to none."""
        o, out = objection, set()
        if re.search(r"\bL\b", o): out.add(policy.L)
        if re.search(r"\bB\b", o): out.add(policy.B)
        if re.search(r"big R\b|\bR\b", o): out.add(policy.R)
        if re.search(r"small r\b|\br\d*\b", o): out.add(policy.r)
        return out

    def _record_lessons(self, st, task, live, objections, conv) -> None:
        """Every lobe is scored for its own contribution and keeps a lesson (its role, what it wrote, its reward),
        so its own adapter can learn from it. R's lesson is its splitting decision (_record_splits)."""
        label_len = len(self.tok(roles.label("r"), add_special_tokens=False)["input_ids"])
        for name, lv in live.items():
            lobe = lv.hand.ident.lobe
            if lobe not in (policy.L, policy.B, policy.r) or not lv.text.strip():
                continue
            hits = sum(1 for o in objections if lobe in self._blamed(o))
            useful = len(lv.hand.written) > label_len + 8
            sc = scoring.role_score(lobe, useful=useful, objections=hits, correct=None)
            st.record_lesson(self.persona, task, lobe, sc, prompt=lv.role_text[:1500] + "\n" + conv[-800:],
                             completion=lv.text[:1200])

    # ---- the turn ----------------------------------------------------------------------------------
    async def turn(self, messages: list[dict], *, tools: list[dict] | None = None, l_budget: int = 200,
                   side_budget: int = 120, with_c: bool = True, max_hands: int = 8,
                   task: str | None = None, seed: dict[str, str] | None = None,
                   workers: int = DEFAULT_WORKERS) -> AsyncIterator[Event]:
        st, me = self.store, self.persona
        late: list[dict] = []
        if st:  # durable state: the person's words go on the Conversation Board; C's late objections arrive first
            last = next((m for m in reversed(messages) if m.get("role") == "user"), None)
            if last:
                st.append(me, "conversation", str(last.get("content") or ""), author="user", ref=task or "")
            late = st.undelivered(me)
            if late:
                messages = list(messages) + [{"role": "system", "content": "Late correction from C about an earlier "
                    "answer; say so plainly if it was wrong: " + " | ".join(v["observation"] for v in late)}]
                st.mark_delivered(me, [v["id"] for v in late])
        resumed = None
        if st:  # a returned result settles the effect it belongs to (the id is derived from the effect)
            for m in messages:
                if m.get("role") == "tool" and str(m.get("tool_call_id", "")).startswith("call_"):
                    st.settle_prefix(me, str(m["tool_call_id"])[5:],
                                     "failed" if str(m.get("content", "")).lower().startswith("error") else "committed",
                                     str(m.get("content", ""))[:300])
        if st and tools and messages and messages[-1].get("role") == "tool":
            # ch. 13: a client ran the tool and sent the result back; execution continues from the durable
            # Blueprint and Sketchpad, not from anything a worker kept in memory.
            plan = [e["content"] for e in st.snapshot(me, "blueprint")][-3:]
            done = [e["content"] for e in st.snapshot(me, "sketchpad")][-6:]
            resumed = ("Execution resumes after a tool result arrived. Strategy so far: " + " / ".join(plan)
                       + ". Calls already made: " + " / ".join(done) + ". Use the new result, then finish or call again.")
        conv = self.conversation(messages)
        self._turns += 1
        prefix = f"{self.persona}.T{self._turns}."
        live: dict[str, Live] = {}
        out: asyncio.Queue = asyncio.Queue()
        counter = {"lane": 0, "round": 0, "limited": 0}
        objections: list[str] = []

        def start(name: str, lobe: str, role_text: str, budget: int, lane: str | None = None, tag: str = "",
                  parent: str = "") -> None:
            if name in live or len(live) >= max_hands:
                out.put_nowait(Event("note", f"no room for {name}", name))
                if st:  # ch. 07: a limit is recorded; the mind never claims every lane ran
                    counter["limited"] += 1
                st.append(me, "sketchpad", f"capacity limit: {name} did not start (max {max_hands} hands)",
                              author="runtime", ref=task or "")
                return
            hand = self.engine.add_hand(prefix + name, policy.Ident(self.persona, lobe, lane))
            lv = Live(hand, budget, role_text=role_text)
            lv.next_id = int(self.engine.prefill(hand, self.prompt_ids(conv, role_text)).argmax())
            opening = roles.label(lobe, tag) + (seed or {}).get(lobe, "")
            lv.queue = self.tok(opening, add_special_tokens=False)["input_ids"]
            live[name] = lv
            if st:
                st.register_lane(me, prefix + name, role=lobe, parent=parent, responsibility=tag or role_text[:80],
                                 objective=role_text[:200], reason="opened by " + (parent or "the request"))

        start("L", policy.L, roles.L_ROLE, l_budget)
        if resumed:
            counter["lane"] += 1
            lane = f"R{counter['lane']}"
            out.put_nowait(Event("lane", {"opened": lane, "resumed": True}, "L"))
            start(lane, policy.R, roles.R_ROLE.format(task=resumed), side_budget, lane=lane, tag="resumed",
                  parent=prefix + "L")
        # B and C start with L, but L is never held up by their reading of the conversation: they join
        # as soon as L has its first word (on one small device their prompts are read in turn).
        pending = [("B", policy.B, roles.B_ROLE, side_budget)]
        if with_c:
            pending.append(("C", policy.C, roles.C_ROLE, max(side_budget, l_budget)))
        calls: list[dict] = []
        speech = SpeechFilter()
        speech_all = {"t": ""}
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
                        start(lane, policy.B, roles.LANE_ROLE.format(scope=m.group(2).strip()), side_budget, tag=m.group(1), parent=prefix + name)
            if role == policy.B:
                for m in TAG["assign"].finditer(lv.text):
                    if tools and not acted(lv, "assign", m.group(0)):
                        counter["lane"] += 1
                        lane = f"R{counter['lane']}"
                        out.put_nowait(Event("lane", {"opened": lane, "task": m.group(2).strip()}, name))
                        start(lane, policy.R, roles.R_ROLE.format(task=m.group(2).strip()), side_budget,
                              lane=lane, tag=m.group(1), parent=prefix + name)
                        for part in DEFAULT_PARTS[:workers]:
                            counter["lane"] += 1
                            worker = f"r{counter['lane']}"
                            out.put_nowait(Event("lane", {"opened": worker, "part": part, "default": True}, lane))
                            start(worker, policy.r, roles.r_ROLE.format(part=part), max(side_budget // 2, 16),
                                  lane=lane, tag=part[:20], parent=prefix + lane)
            if role == policy.R:
                for m in TAG["spawn"].finditer(lv.text):
                    if not acted(lv, "spawn", m.group(0)):
                        counter["lane"] += 1
                        worker = f"r{counter['lane']}"
                        out.put_nowait(Event("lane", {"opened": worker, "part": m.group(1).strip()}, name))
                        start(worker, policy.r, roles.r_ROLE.format(part=m.group(1).strip()), max(side_budget // 2, 16),
                              lane=lv.hand.ident.lane, tag=m.group(1).strip()[:20], parent=prefix + name)
            if role in (policy.R, policy.r) and tools:
                for m in TAG["tool"].finditer(lv.text):
                    if not acted(lv, "tool", m.group(0)):
                        try:
                            call = json.loads(m.group(1))
                            if any(t.get("function", {}).get("name") == call.get("name") for t in tools):
                                eff = Store.effect_id(call.get("name", ""), call.get("arguments", {}))
                                if st and st.reserve(me, eff, task=task or "", resource=call.get("name", "")) is None:
                                    out.put_nowait(Event("note", "duplicate effect refused: " + call.get("name", ""), name))
                                    continue
                                call["effect"] = eff
                                calls.append(call)
                                if st:
                                    st.append(me, "sketchpad", json.dumps(call), author=lv.hand.ident.lobe, ref=task or "")
                                out.put_nowait(Event("tool_call", call, name))
                        except Exception:  # noqa: BLE001 -- a malformed call is not sent
                            out.put_nowait(Event("note", "malformed tool call", name))
            if role == policy.C:
                for m in OBJECT.finditer(lv.text):
                    if not acted(lv, "object", m.group(1)):
                        out.put_nowait(Event("objection", m.group(1).strip(), name))
                        objections.append(m.group(1).strip())
                        if st:
                            st.verdict(me, m.group(1).strip(), task=task or "", role="L", severity="medium",
                                       evidence=lv.text[-300:])

        try:
            while True:
                if pending and len(live["L"].hand.written) > label_len:
                    start(*pending.pop(0))
                if st and task and (st.task(me, task) or {}).get("cancelled"):
                    out.put_nowait(Event("note", "cancelled", "L"))
                    break
                active = [n for n, lv in live.items() if not lv.done]
                if live["L"].done and (not tools or not [n for n in active if live[n].hand.ident.lobe in (policy.B, policy.R, policy.r)] ) and not pending:
                    break
                if not active:
                    break
                stepping = []
                counter["round"] += 1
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
                    lv.text += self.tok.decode([tok_id])
                    lv.steps.append(counter["round"])
                    stepping.append((name, lv, tok_id))
                if stepping:
                    # every hand writes its token in ONE batched pass: the step costs about the same for one
                    # hand or for six, so L is not slowed by the hands beside it
                    logits = await asyncio.to_thread(self.engine.forward_batch, [lv.hand for _, lv, _ in stepping],
                                                     [t for _, _, t in stepping])
                    for (name, lv, tok_id), lg in zip(stepping, logits):
                        lv.next_id = int(lg.argmax())
                        if name == "L" and len(lv.hand.written) > label_len:
                            said = speech.feed(self.tok.decode([tok_id]))
                            if said:
                                speech_all["t"] += said
                                out.put_nowait(Event("token", said, "L"))
                        after(name, lv)
                while not out.empty():
                    yield out.get_nowait()
            rest = speech.flush()
            speech_all["t"] += rest
            if rest:
                out.put_nowait(Event("token", rest, "L"))
            while not out.empty():
                yield out.get_nowait()
            if st:
                self._record_splits(st, task or "", live, objections, max_hands, counter["limited"], conv)
                self._record_lessons(st, task or "", live, objections, conv)
                st.append(me, "conversation", speech_all["t"], author="L", ref=task or "")
                for n, lv in live.items():
                    if lv.hand.ident.lobe == policy.B and lv.text.strip():
                        st.append(me, "blueprint", lv.text.strip(), author="B", ref=task or "")
                    st.finish_lane(me, prefix + n, "done" if lv.done else "failed",
                                   "" if lv.done else "stopped before finishing")
            yield Event("done", {"calls": calls, "hands": {n: lv.text for n, lv in live.items()}})
        finally:
            for lv in live.values():
                self.engine.remove_hand(lv.hand.name)
