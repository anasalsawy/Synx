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
import uuid
import re
from dataclasses import dataclass, field
from typing import AsyncIterator

from . import policy, roles
from .engine import Engine, Hand
from . import scoring, temporal
from .embedder import Embedder
import datetime as dt
from .store import Store

TAG = {"remember": re.compile(r"<remember kind=\"(episodic|semantic|procedural)\"(?: subject=\"([^\"]*)\")?>(.*?)</remember>", re.S),
       "correct": re.compile(r"<correct id=\"(m_[0-9a-f]+)\">(.*?)</correct>", re.S),
       "commit": re.compile(r"<commit(?: due=\"([^\"]*)\")?>(.*?)</commit>", re.S),
       "done": re.compile(r"<done id=\"(m_[0-9a-f]+)\">(.*?)</done>", re.S),
       "b_lane": re.compile(r"<b_lane name=\"([^\"]*)\">(.*?)</b_lane>", re.S),
       "to_task": re.compile(r"<to_task id=\"([^\"]*)\">(.*?)</to_task>", re.S),
       "cancel": re.compile(r"<cancel_task id=\"([^\"]*)\"\s*/>"),
       "assign": re.compile(r"<assign name=\"([^\"]*)\">(.*?)</assign>", re.S),
       "no_work": re.compile(r"<no_work\s*/>"),
       "spawn": re.compile(r"<spawn>(.*?)</spawn>", re.S),
       "tool": re.compile(r"<tool_call>(.*?)</tool_call>", re.S)}
OBJECT = re.compile(r"^\s*OBJECT:\s*(.+)$", re.M)


# Adaptive Concurrency manual: every assignment starts with ONE small r; the big R adds workers itself, when
# independent work can finish faster, with no fixed count and no waiting. C objects to missed or wasteful
# splitting and the result is scored (scoring.py) and trains the responsible big R.
DEFAULT_WORKERS = 1
DEFAULT_PARTS = ("carry out the assignment",)


class SpeechFilter:
    """What L says to the person: its control blocks never leave (<b_lane ...>...</b_lane>, routing tags)."""
    BLOCKS = (("<b_lane", "</b_lane>"), ("<to_task", "</to_task>"),
              ("<cancel_task", "/>"))

    def __init__(self) -> None:
        self.buf, self.closer = "", None

    def feed(self, piece: str) -> str:
        self.buf += piece
        out = ""
        while self.buf:
            if self.closer:
                end = self.buf.find(self.closer)
                if end < 0:
                    return out
                self.buf, self.closer = self.buf[end + len(self.closer):], None
                continue
            at = self.buf.find("<")
            if at < 0:
                out, self.buf = out + self.buf, ""
                continue
            tail = self.buf[at:]
            hit = next((c for o, c in self.BLOCKS if tail.startswith(o)), None)
            if hit:
                out, self.buf, self.closer = out + self.buf[:at], self.buf[at:], hit
            elif any(o.startswith(tail) for o, _ in self.BLOCKS):  # could still turn into a block
                out, self.buf = out + self.buf[:at], tail
                return out
            else:
                out, self.buf = out + self.buf[:at + 1], self.buf[at + 1:]
        return out

    def flush(self) -> str:
        out, self.buf, self.closer = ("" if self.closer else self.buf), "", None
        return out


@dataclass
class Flow:
    """One request's cognitive work. Its lifecycle is its own: L finishing speech does not end it, a later request
    can reach it, and everything it does is recorded durably as it happens."""
    id: str
    out: asyncio.Queue = field(default_factory=asyncio.Queue)
    inbox: list = field(default_factory=list)      # what the person said after this flow began; B takes it up
    attached: bool = True                          # a response is still reading this flow's events
    finished: bool = False
    calls: list = field(default_factory=list)
    task_id: str = ""
    decided: bool = False                          # B has said whether tool work is needed (assign or no_work)
    released: bool = False                         # nothing the host must execute is still on its way
    live: dict = field(default_factory=dict)
    task: object = None
    error: str = ""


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
    ready: object = None   # while a hand reads its prompt in the background it is not stepped; the others carry on


class Mind:
    def __init__(self, engine: Engine, tokenizer, *, persona: str = "persona", store=None, session: str = "",
                 tz: dt.timezone = dt.timezone.utc) -> None:
        self.engine, self.tok, self.persona, self.store = engine, tokenizer, persona, store
        self.session, self.tz, self.last_context = session, tz, ""
        self.embedder = Embedder(engine, tokenizer)
        self.pace_seeds = False  # tests only: forced opening words are written one per step, so a lane stays alive as long as they last
        self.recall_floor = 0.28   # calibrated on Qwen3-Embedding: related 0.31-0.54, unrelated 0.12 (tests/test_recall.py)
        self.eos = {tokenizer.eos_token_id, *(i for i in tokenizer.all_special_ids if i is not None)}
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self._turns = 0
        self.flows: dict[str, Flow] = {}
        self.by_task: dict[str, Flow] = {}   # a running task's flow, so only its owner can be reached
        self.l_lock = asyncio.Lock()         # one standing L: one voice at a time, however many tasks are under way
        self.on_finish = None  # called (task id) when a flow has fully finished: the learner is woken here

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

    def execution_conversation(self, messages: list[dict], tools: list[dict] | None) -> str:
        """What the execution side (R and its workers) reads in place of the conversation: no history and no request,
        only the tools it may use and the results of calls already made. What it must do comes from B's assignment."""
        parts = [f"<|im_start|>system\n{roles.SHARED_EXEC}"]
        if tools:
            parts.append("\n\n# Tools\n<tools>\n" + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools) + "\n</tools>")
        parts.append("<|im_end|>\n")
        for m in messages:
            if m.get("role") == "tool":
                content = m.get("content") or ""
                if isinstance(content, list):
                    content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
                parts.append(f"<|im_start|>user\n[result of a tool call] {content}<|im_end|>\n")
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
    async def _run(self, fl: Flow, messages: list[dict], *, tools: list[dict] | None = None, l_budget: int = 200,
                   side_budget: int = 120, with_c: bool = True, with_b: bool = True, max_hands: int = 8,
                   task: str | None = None, seed: dict[str, str] | None = None,
                   workers: int = DEFAULT_WORKERS) -> None:
        st, me = self.store, self.persona
        asked = list(messages)  # as the client sent it, before the mind's own notes are added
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
        if st:  # one memory and one sense of time for the whole mind: every lobe reads the same account
            last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
            st.note_interaction(me, session=self.session, task=task or "")
            self.last_context = temporal.brief(st, me, str((last_user or {}).get("content") or ""), tz=self.tz,
                                               exclude=task or "", recall_k=0)  # recall is B's work, as reasoning develops
            messages = list(messages) + [{"role": "system", "content": "What this mind knows now, from its own memory "
                         "and clock: " + self.last_context}]  # after the conversation: its start stays the same turn to turn
        resumed = None
        if st:  # a returned result settles the effect it belongs to (the id is derived from the effect)
            for m in messages:
                if m.get("role") == "tool" and str(m.get("tool_call_id", "")).startswith("call_"):
                    st.settle_prefix(me, str(m["tool_call_id"])[5:],
                                     "failed" if str(m.get("content", "")).lower().startswith("error") else "committed",
                                     str(m.get("content", ""))[:300])
        if st and tools and asked and asked[-1].get("role") == "tool":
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
        out = fl.out
        fl.live = live

        def emit(ev: Event) -> None:
            """Every lane event is recorded durably as it happens; a response still reading the flow also gets it."""
            if st and task and ev.kind in ("lane", "objection", "tool_call", "note", "recall"):
                st.task_event(me, task, {"kind": ev.kind, "data": ev.data, "hand": ev.hand})
            if fl.attached:
                out.put_nowait(ev)
        counter = {"lane": 0, "round": 0, "limited": 0}
        objections: list[str] = []

        conv_ids = self.tok(conv, add_special_tokens=False)["input_ids"]  # what L, B and C read alike
        exec_conv = self.execution_conversation(messages, tools)           # what R and its workers read instead
        exec_ids = self.tok(exec_conv, add_special_tokens=False)["input_ids"]

        def start(name: str, lobe: str, role_text: str, budget: int, lane: str | None = None, tag: str = "",
                  parent: str = "", sync: bool = False) -> None:
            if name in live or len(live) >= max_hands:
                emit(Event("note", f"no room for {name}", name))
                if st:  # ch. 07: a limit is recorded; the mind never claims every lane ran
                    counter["limited"] += 1
                st.append(me, "sketchpad", f"capacity limit: {name} did not start (max {max_hands} hands)",
                              author="runtime", ref=task or "")
                return
            hand = self.engine.add_hand(prefix + name, policy.Ident(self.persona, lobe, lane))
            lv = Live(hand, budget, role_text=role_text)
            execution = lobe in (policy.R, policy.r)
            base, base_ids = (exec_conv, exec_ids) if execution else (conv, conv_ids)
            ids = self.prompt_ids(base, role_text)
            plen = len(base_ids) if ids[:len(base_ids)] == base_ids else 0

            op = self.tok(roles.label(lobe, tag) + (seed or {}).get(lobe, ""), add_special_tokens=False)["input_ids"]

            async def read_prompt(lv=lv, hand=hand, ids=ids, plen=plen, op=op, big=sync) -> None:
                gen = self.engine.prefill_iter(hand, ids, prefix_len=plen, chunk=96 if big else 24)

                def advance():  # one chunk per call: a hand's prompt never holds up a step for more than one chunk
                    try:
                        next(gen)
                    except StopIteration as done:
                        return done.value
                    return None
                logits = None
                while logits is None:
                    logits = await self.engine.run(advance)
                lv.next_id = int(logits.argmax())
                # the words every hand opens with are forced, so they are read as one chunk, not one step each;
                # only the last is left to the loop, which then asks the model for the first free word
                if len(op) > 1 and not hand.stop and not self.pace_seeds:
                    await self.engine.run(self.engine.forward, hand, op[:-1])
                    lv.text += self.tok.decode(op[:-1])
                lv.queue = list(op) if self.pace_seeds else (op[-1:] if len(op) > 1 else list(op))
            lv.ready = asyncio.ensure_future(read_prompt())  # background: the hands already writing carry on
            live[name] = lv
            if st and lobe == policy.L:  # the one standing L: its physical hand changes, its identity does not
                st.register_lane(me, f"{me}.L", role=lobe, responsibility="the persona's conversational voice",
                                 objective="speak with the person; hold the persona's one history",
                                 reason="standing")
            elif st:
                st.register_lane(me, prefix + name, role=lobe, parent=parent, responsibility=tag or role_text[:80],
                                 objective=role_text[:200], reason="opened by " + (parent or "the request"))

        await self.l_lock.acquire()  # the persona has one L: a second message waits its turn to be answered
        l_held = {"on": True}

        def let_go_of_l() -> None:
            if l_held["on"]:
                l_held["on"] = False
                self.l_lock.release()
        start("L", policy.L, roles.L_ROLE, l_budget, sync=True)
        await live["L"].ready  # L's own prompt is the one thing the first word waits for
        live["L"].ready = None
        if resumed:
            counter["lane"] += 1
            lane = f"R{counter['lane']}"
            emit(Event("lane", {"opened": lane, "resumed": True}, "L"))
            start(lane, policy.R, roles.R_ROLE.format(task=resumed), side_budget, lane=lane, tag="resumed",
                  parent=prefix + "L")
        # B and C start with L, but L is never held up by their reading of the conversation: they join
        # as soon as L has its first word (on one small device their prompts are read in turn).
        pending = [("B", policy.B, roles.B_ROLE, side_budget)] if with_b else []
        fl.decided = not with_b
        if with_c:
            pending.append(("C", policy.C, roles.C_ROLE, max(side_budget, l_budget)))
        calls: list[dict] = []
        fl.calls = calls
        speech = SpeechFilter()
        speech_all = {"t": ""}
        label_len = len(self.tok(roles.label("L"), add_special_tokens=False)["input_ids"])

        def acted(lv: Live, kind: str, key: str) -> bool:
            k = (kind, key)
            if k in lv.seen:
                return True
            lv.seen[k] = True
            return False

        surfaced: set[str] = set()   # memories already in this mind's active context: not fetched again
        RECALL_EVERY = 160           # characters of B's own reasoning between looks at memory
        user_words = next((str(m.get("content") or "") for m in reversed(asked) if m.get("role") == "user"), "")

        async def index_pending() -> None:
            for m in st.unembedded(me, 6):
                st.set_vector(me, m["id"], await self.embedder.aembed((m.get("subject") or "") + " " + m["content"]))

        async def recall_into(lv: Live, query: str) -> None:
            """B's own act of remembering: by meaning, into B's own context; nothing waits for it."""
            try:
                await index_pending()
                hits = st.similar(me, await self.embedder.aembed(query, query=True), k=2, exclude=surfaced, floor=self.recall_floor)
                hits = [h for h in hits if h["content"] not in conv]
                if not hits or lv.done or lv.hand.stop:
                    return
                now, notes = st.clock(), []
                for h in hits:
                    surfaced.add(h["id"])
                    age = temporal.humanize(now - h["learned"])
                    stale = " It may have changed since; check before relying on it." if (
                        h["kind"] == "semantic" and now - h["learned"] > temporal.STALE_DAYS * 86400) else ""
                    replaces = f" This replaces an earlier understanding: {h['was']}." if h.get("was") else ""
                    notes.append(f"[Recalled {h['id']} ({h['kind']}, learned {age} ago, current): {h['content']}.{replaces}{stale}]")
                    emit(Event("recall", {"id": h["id"], "sim": round(h["sim"], 3)}, lv.hand.name))
                lv.queue += self.tok("\n" + "\n".join(notes) + "\n", add_special_tokens=False)["input_ids"]
            except Exception as e:  # noqa: BLE001 -- said plainly in the task record, never silent
                emit(Event("note", f"recall failed: {e!r}", lv.hand.name))
            finally:
                lv.seen[("recall", "busy")] = False

        def look_at_memory(lv: Live) -> None:
            if not st or lv.seen.get(("recall", "busy")):
                return
            mark = lv.seen.get(("recall", "mark"))
            if mark is None:
                query = user_words  # the question itself, the first time B looks
            elif len(lv.text) - mark >= RECALL_EVERY and lv.text.rstrip()[-1:] in ".!?\n:;":
                query = user_words + " " + lv.text[-300:]  # what B is now thinking about pulls up what it reminds it of
            else:
                return
            lv.seen[("recall", "busy")] = True
            lv.seen[("recall", "mark")] = len(lv.text)
            lv.seen[("recall", "task")] = asyncio.ensure_future(recall_into(lv, query))

        def route_to_task(target: str, words: str, name: str) -> None:
            other = self.by_task.get(target)
            if other is None or other is fl or other.finished:
                emit(Event("note", f"{target} is not running; nothing was passed to it", name))
                if st:
                    st.append(me, "sketchpad", f"person said about {target} (not running): {words}", author="L", ref=task or "")
                return
            other.inbox.append(words)
            if st:
                st.task_event(me, target, {"kind": "note", "data": "the person added: " + words[:200], "hand": "L"})
            emit(Event("note", f"passed to the owner of {target}", name))

        def stop_task(target: str, name: str) -> None:
            if st and target != task and st.cancel_task(me, target):
                emit(Event("note", f"cancelled {target} only", name))
            else:
                emit(Event("note", f"{target} could not be cancelled (not running here)", name))

        def after(name: str, lv: Live) -> None:
            """What a hand's newest words ask for."""
            role = lv.hand.ident.lobe
            if role in (policy.L,):
                for m in TAG["to_task"].finditer(lv.text):  # L passes the person's words to the one task they concern
                    if not acted(lv, "to_task", m.group(0)):
                        route_to_task(m.group(1), m.group(2).strip(), name)
                for m in TAG["cancel"].finditer(lv.text):  # and stops only the task the person named
                    if not acted(lv, "cancel", m.group(0)):
                        stop_task(m.group(1), name)
                for m in TAG["b_lane"].finditer(lv.text):
                    if not acted(lv, "b_lane", m.group(0)):
                        counter["lane"] += 1
                        lane = f"B{counter['lane']}"
                        emit(Event("lane", {"opened": lane, "scope": m.group(2).strip()}, name))
                        start(lane, policy.B, roles.LANE_ROLE.format(scope=m.group(2).strip()), side_budget, tag=m.group(1), parent=prefix + name)
            if role == policy.B and len(lv.hand.written) > label_len:
                look_at_memory(lv)
            if role == policy.B and st:  # B keeps the mind's memory: what it writes in these tags is stored, with time
                for m in TAG["remember"].finditer(lv.text):
                    if not acted(lv, "remember", m.group(0)):
                        st.remember(me, m.group(1), m.group(3).strip(), subject=m.group(2) or "", task=task or "",
                                    provenance="B in " + (task or "a turn"))
                for m in TAG["correct"].finditer(lv.text):
                    if not acted(lv, "correct", m.group(0)):
                        try:
                            st.correct(me, m.group(1), m.group(2).strip(), provenance="B in " + (task or "a turn"))
                        except Exception as e:  # a wrong id corrects nothing and is said so on the sketchpad
                            st.append(me, "sketchpad", f"correction refused: {e}", author="runtime", ref=task or "")
                for m in TAG["commit"].finditer(lv.text):
                    if not acted(lv, "commit", m.group(0)):
                        st.remember(me, "commitment", m.group(2).strip(), task=task or "",
                                    due=temporal.parse_due(m.group(1) or "", st.clock(), self.tz),
                                    provenance="B in " + (task or "a turn"))
                for m in TAG["done"].finditer(lv.text):
                    if not acted(lv, "done", m.group(0)):
                        st.fulfil(me, m.group(1), m.group(2).strip())
                if lv.seen.get(("indexed", len(lv.seen))) is None and any(
                        k[0] in ("remember", "correct", "commit") for k in lv.seen):
                    lv.seen[("indexed", len(lv.seen))] = True
                    asyncio.ensure_future(index_pending())
            if role == policy.B and name == "B" and not fl.decided and (
                    TAG["assign"].search(lv.text) or TAG["no_work"].search(lv.text)):
                fl.decided = True  # B has made the decision the host's reply depends on; the rest of its thinking is its own
            if role == policy.B:
                for m in TAG["assign"].finditer(lv.text):
                    if tools and not acted(lv, "assign", m.group(0)):
                        counter["lane"] += 1
                        lane = f"R{counter['lane']}"
                        emit(Event("lane", {"opened": lane, "task": m.group(2).strip()}, name))
                        start(lane, policy.R, roles.R_ROLE.format(task=m.group(2).strip()), side_budget,
                              lane=lane, tag=m.group(1), parent=prefix + name)
                        for part in DEFAULT_PARTS[:workers]:
                            counter["lane"] += 1
                            worker = f"r{counter['lane']}"
                            emit(Event("lane", {"opened": worker, "part": part, "default": True}, lane))
                            start(worker, policy.r, roles.r_ROLE.format(part=part), max(side_budget // 2, 16),
                                  lane=lane, tag=part[:20], parent=prefix + lane)
            if role == policy.R:
                for m in TAG["spawn"].finditer(lv.text):
                    if not acted(lv, "spawn", m.group(0)):
                        counter["lane"] += 1
                        worker = f"r{counter['lane']}"
                        emit(Event("lane", {"opened": worker, "part": m.group(1).strip()}, name))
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
                                    emit(Event("note", "duplicate effect refused: " + call.get("name", ""), name))
                                    continue
                                call["effect"] = eff
                                calls.append(call)
                                if st:
                                    st.append(me, "sketchpad", json.dumps(call), author=lv.hand.ident.lobe, ref=task or "")
                                emit(Event("tool_call", call, name))
                        except Exception:  # noqa: BLE001 -- a malformed call is not sent
                            emit(Event("note", "malformed tool call", name))
            if role == policy.C:
                for m in OBJECT.finditer(lv.text):
                    if not acted(lv, "object", m.group(1)):
                        emit(Event("objection", m.group(1).strip(), name))
                        objections.append(m.group(1).strip())
                        if st:
                            st.verdict(me, m.group(1).strip(), task=task or "", role="L", severity="medium",
                                       evidence=lv.text[-300:])

        speech_ended = False

        def carrying() -> bool:
            """Is something the host must execute still on its way? B has not yet decided whether tool work is
            needed, or an execution hand of this request has not yet asked for its first call. (B's remaining
            thinking, C, memory and learning are not waited for.)"""
            if not tools:
                return False
            if not fl.decided:
                return True
            return any(lv.hand.ident.lobe in (policy.R, policy.r) and not lv.done
                       and not any(k[0] == "tool" for k in lv.seen) for lv in live.values())
        self.engine.active_turns += 1
        try:
            while True:
                if pending and len(live["L"].hand.written) > label_len:
                    start(*pending.pop(0))
                if st and task and counter["round"] % 50 == 0:
                    st.touch_task(me, task)  # heartbeat: a long quiet flow is not a dead one
                if st and task and (st.task(me, task) or {}).get("cancelled"):
                    emit(Event("note", "cancelled", "L"))
                    break
                while fl.inbox:  # the person spoke again while this work is under way: B (task owner) takes it up
                    said = fl.inbox.pop(0)
                    owner = next((lv for lv in live.values() if lv.hand.ident.lobe == policy.B and not lv.done), None)
                    if owner is not None:
                        owner.queue += self.tok("\n[The person has just said, while this work is under way: "
                                                + said[:400] + "]\n", add_special_tokens=False)["input_ids"]
                        emit(Event("note", "the person spoke again; B has it", "B"))
                    else:
                        emit(Event("note", "the person spoke again; B had already finished", "B"))
                active = [n for n, lv in live.items() if not lv.done]
                if "B" in live and live["B"].done:
                    fl.decided = True
                if speech_ended and not fl.released and not carrying():
                    fl.released = True
                    emit(Event("carry_over", None, "L"))
                if live["L"].done and not speech_ended:
                    # the answer is complete: say so at once. B (memory, strategy), C (verification) and execution
                    # carry on until they finish; nothing the person receives waits for them
                    rest = speech.flush()
                    speech_all["t"] += rest
                    if rest:
                        emit(Event("token", rest, "L"))
                    let_go_of_l()
                    if st:
                        st.append(me, "conversation", speech_all["t"], author="L", ref=task or "")
                    emit(Event("speech_end", speech_all["t"], "L"))
                    speech_ended = True
                if not active and (not pending or live["L"].done):
                    break
                stepping = []
                counter["round"] += 1
                for name in list(active):
                    lv = live[name]
                    if lv.done:
                        continue
                    if lv.ready is not None:
                        if not lv.ready.done():
                            continue
                        lv.ready.result()  # a failed prompt read is an error, not silence
                        lv.ready = None
                    if lv.queue:
                        tok_id = lv.queue.pop(0)
                    else:
                        tok_id = lv.next_id
                        if tok_id in self.eos or len(lv.hand.written) >= lv.budget:
                            if lv.seen.get(("recall", "busy")) and len(lv.hand.written) < lv.budget:
                                continue  # what B is remembering has not arrived yet: B does not finish without it
                            lv.done = True
                            continue
                    lv.text += self.tok.decode([tok_id])
                    lv.steps.append(counter["round"])
                    stepping.append((name, lv, tok_id))
                if stepping:
                    # every hand writes its token in ONE batched pass: the step costs about the same for one
                    # hand or for six, so L is not slowed by the hands beside it
                    nxt = await self.engine.step([lv.hand for _, lv, _ in stepping], [t for _, _, t in stepping])
                    for (name, lv, tok_id), nid in zip(stepping, nxt):
                        lv.next_id = nid
                        if name == "L" and len(lv.hand.written) > label_len:
                            said = speech.feed(self.tok.decode([tok_id]))
                            if said:
                                speech_all["t"] += said
                                emit(Event("token", said, "L"))
                        after(name, lv)
                else:  # nothing ready this round (hands still reading their prompts): wait for one, don't spin
                    waiting = [lv.ready for lv in live.values() if lv.ready is not None and not lv.ready.done()]
                    waiting += [t for lv in live.values() for k, t in lv.seen.items()
                                if k == ("recall", "task") and not t.done()]
                    if waiting:
                        await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                await asyncio.sleep(0)  # a response reading this flow, and other flows, get their turn
            if not speech_ended:
                rest = speech.flush()
                speech_all["t"] += rest
                if rest:
                    emit(Event("token", rest, "L"))
                if st:
                    st.append(me, "conversation", speech_all["t"], author="L", ref=task or "")
                emit(Event("speech_end", speech_all["t"], "L"))
            if st:
                self._record_splits(st, task or "", live, objections, max_hands, counter["limited"], conv)
                self._record_lessons(st, task or "", live, objections, conv)
                for n, lv in live.items():
                    if lv.hand.ident.lobe == policy.B and lv.text.strip():
                        st.append(me, "blueprint", lv.text.strip(), author="B", ref=task or "")
                    if lv.hand.ident.lobe != policy.L:  # L is standing: it does not end with a task
                        st.finish_lane(me, prefix + n, "done" if lv.done else "failed",
                                       "" if lv.done else "stopped before finishing")
            if st and task:
                was_cancelled = bool((st.task(me, task) or {}).get("cancelled"))
                st.finish_task(me, task, "cancelled" if was_cancelled else "done")
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 -- a failed flow is recorded as failed, never as done
            failed_with = repr(e)
            emit(Event("note", f"the work failed: {failed_with}", "L"))
            if st and task:
                st.finish_task(me, task, "failed")
            fl.error = failed_with
            raise
        finally:
            let_go_of_l()
            fl.finished = True
            self.flows.pop(fl.id, None)
            if task and self.by_task.get(task) is fl:
                self.by_task.pop(task)
            self.engine.active_turns -= 1
            for lv in live.values():
                lv.hand.stop = True
            for lv in live.values():
                if lv.ready is not None:
                    await asyncio.wait([lv.ready])
                self.engine.remove_hand(lv.hand.name)
            if self.on_finish and task:
                self.on_finish(task)

    # ---- the response: a reader of a flow, never its owner ----------------------------------------
    async def turn(self, messages: list[dict], *, tools: list[dict] | None = None, task: str | None = None,
                   **kw) -> AsyncIterator[Event]:
        """Start (or join) the cognitive work for this request and stream what L says. The response ends when L
        has finished speaking, whether or not tools are involved: B, C, R and r keep working, recorded durably,
        and their later calls travel with the host's next round trip for that work (its tool-result request)."""
        st, me = self.store, self.persona
        fl = Flow(id=uuid.uuid4().hex[:10], task_id=task or "")
        self.flows[fl.id] = fl
        if task:
            self.by_task[task] = fl
        fl.task = asyncio.ensure_future(self._run(fl, messages, tools=tools, task=task, **kw))
        try:
            held = False
            while True:
                getter = asyncio.ensure_future(fl.out.get())
                await asyncio.wait({getter, fl.task}, return_when=asyncio.FIRST_COMPLETED)
                if not getter.done():
                    getter.cancel()
                    if fl.task.exception():
                        raise fl.task.exception()
                    break
                ev = getter.result()
                if ev.kind == "speech_end":
                    yield ev
                    # HTTP completion is not cognitive completion: the reply ends when L has spoken and what the host
                    # must execute is on its way (or L said it cannot answer without a result)
                    held = bool(tools and not fl.released)
                    if not held:
                        break
                elif ev.kind == "carry_over" and held:
                    break
                else:
                    yield ev
        finally:
            fl.attached = False
        calls = (self.deliver_calls() if st else list(fl.calls)) if tools else []
        yield Event("done", {"calls": calls, "hands": {n: lv.text for n, lv in fl.live.items()}})

    async def settle(self) -> None:
        """Wait until every flow of this mind has fully finished (for callers that need the whole outcome)."""
        while self.flows:
            done, _ = await asyncio.wait([f.task for f in list(self.flows.values())])
            for t in done:
                t.result()  # a flow that failed is an error, not silence

    def deliver_calls(self) -> list[dict]:
        """Calls any lane has issued that the person's client has not yet been given, from this request's work and
        from earlier work that went on after its answer (durable: they survive a restart)."""
        calls = self.store.pending_calls(self.persona)
        self.store.mark_calls_delivered(self.persona, calls)
        return [c["call"] for c in calls]
