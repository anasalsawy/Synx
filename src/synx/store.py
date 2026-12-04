"""Durable shared state (manual chapters 07, 08, 10, 11, 13).

One SQLite file outside any inference worker holds, per persona: the three append-only boards
(Conversation Board, Execution Blueprint, Execution Sketchpad), the lane registry, the effect
ledger, C's verdicts (with late-correction delivery) and durable tasks. Every call names the
persona; a call without one is refused. Nothing is erased: a correction supersedes an entry.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
import math
import re

BOARDS = ("conversation", "blueprint", "sketchpad")
SCHEMA = """
create table if not exists boards(persona text not null, scope text not null, board text not null,
  seq integer not null, author text not null, ref text, ts real not null, content text not null,
  provenance text, supersedes integer, primary key(persona, scope, board, seq));
create table if not exists lanes(persona text not null, lane text not null, parent text, role text not null,
  responsibility text, objective text, context_refs text, permissions text, reason text,
  status text not null, created real not null, finished real, evidence text, primary key(persona, lane));
create table if not exists effects(persona text not null, effect text not null, op text not null, task text,
  resource text, status text not null, evidence text, ts real not null, primary key(persona, effect));
create table if not exists verdicts(id text primary key, persona text not null, role text, task text,
  requirement text, observation text not null, evidence text, severity text, confidence real,
  correction text, status text not null, ts real not null, delivered integer not null default 0);
create table if not exists spawn_decisions(id text primary key, persona text not null, task text, big_r text,
  record text not null, local real, global_score real, reward real, correct integer, ts real not null);
create table if not exists training_examples(id text primary key, persona text not null, role text not null,
  prompt text not null, completion text not null, reward real not null, source text, ts real not null, used_in text,
  local real, task text);
create table if not exists memories(id text primary key, persona text not null, kind text not null,
  subject text, content text not null, learned real not null, valid_from real not null, valid_until real,
  status text not null, supersedes text, provenance text, due real, done real, task text, evidence text);
create index if not exists mem_by on memories(persona, status, kind, learned);
create table if not exists interactions(persona text not null, ts real not null, session text, task text);
create index if not exists inter_by on interactions(persona, ts);
create table if not exists mem_vec(persona text not null, id text not null, dim integer not null, vec blob not null,
  primary key(persona, id));
create virtual table if not exists mem_fts using fts5(persona unindexed, subject, content, tokenize='porter');
create table if not exists tasks(id text primary key, persona text not null, status text not null,
  created real not null, updated real not null, cancelled integer not null default 0, events text not null default '[]');
"""


class StoreError(RuntimeError):
    pass


class Store:
    def __init__(self, path: str) -> None:
        if not path:
            raise StoreError("no durable store configured (SYNX_DB): the mind refuses to run without memory")
        self.path = path
        self.clock = time.time  # the mind's sense of now; tests advance it, nothing else changes
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)
            cols = {r[1] for r in c.execute("pragma table_info(training_examples)")}
            for col, typ in (("local", "real"), ("task", "text")):  # databases from before lessons for every role
                if col not in cols:
                    c.execute(f"alter table training_examples add column {col} {typ}")
            tcols = {r[1] for r in c.execute("pragma table_info(tasks)")}
            if "goal" not in tcols:
                c.execute("alter table tasks add column goal text")

    @classmethod
    def from_env(cls) -> "Store":
        return cls(os.environ.get("SYNX_DB", ""))

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("pragma journal_mode=wal")
        return c

    @staticmethod
    def _who(persona: str) -> str:
        if not persona or not isinstance(persona, str):
            raise StoreError("every durable call names its persona")
        return persona

    # ---- boards ------------------------------------------------------------------------------------
    def append(self, persona: str, board: str, content: str, *, scope: str = "personal", author: str = "L",
               ref: str = "", provenance: str = "", supersedes: int | None = None) -> int:
        self._who(persona)
        if board not in BOARDS:
            raise StoreError(f"unknown board {board}")
        with self._lock, self._conn() as c:
            c.execute("begin immediate")  # sequence allocation is transactional
            try:
                if supersedes is not None and not c.execute(
                        "select 1 from boards where persona=? and scope=? and board=? and seq=?",
                        (persona, scope, board, supersedes)).fetchone():
                    raise StoreError("cannot supersede an entry that is not on this persona's board")
                seq = (c.execute("select coalesce(max(seq),0) from boards where persona=? and scope=? and board=?",
                                 (persona, scope, board)).fetchone()[0]) + 1
                c.execute("insert into boards values(?,?,?,?,?,?,?,?,?,?)",
                          (persona, scope, board, seq, author, ref, self.clock(), content, provenance, supersedes))
                c.execute("commit")
            except Exception:
                c.execute("rollback")
                raise
        return seq

    def snapshot(self, persona: str, board: str, *, scope: str = "personal", after: int = 0,
                 include_superseded: bool = False) -> list[dict]:
        """A consistent read; with `after` it returns only the events since a snapshot's last seq."""
        self._who(persona)
        with self._conn() as c:
            rows = [dict(r) for r in c.execute(
                "select * from boards where persona=? and scope=? and board=? and seq>? order by seq",
                (persona, scope, board, after))]
        if include_superseded:
            return rows
        with self._conn() as c:
            gone = {r[0] for r in c.execute(
                "select supersedes from boards where persona=? and scope=? and board=? and supersedes is not null",
                (persona, scope, board))}
        return [r for r in rows if r["seq"] not in gone]

    # ---- lane registry (ch. 07) --------------------------------------------------------------------
    def register_lane(self, persona: str, lane: str, *, role: str, parent: str = "", responsibility: str = "",
                      objective: str = "", context_refs: list | None = None, permissions: list | None = None,
                      reason: str = "") -> None:
        self._who(persona)
        with self._lock, self._conn() as c:
            c.execute("insert or replace into lanes values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (persona, lane, parent, role, responsibility, objective, json.dumps(context_refs or []),
                       json.dumps(permissions or []), reason, "active", self.clock(), None, ""))

    def finish_lane(self, persona: str, lane: str, status: str, evidence: str = "") -> None:
        """status: done | failed | waived. A failed lane stays an unresolved responsibility."""
        self._who(persona)
        with self._lock, self._conn() as c:
            c.execute("update lanes set status=?, finished=?, evidence=? where persona=? and lane=?",
                      (status, self.clock(), evidence, persona, lane))

    def lanes(self, persona: str) -> list[dict]:
        self._who(persona)
        with self._conn() as c:
            return [dict(r) for r in c.execute("select * from lanes where persona=? order by created", (persona,))]

    def unresolved(self, persona: str) -> list[dict]:
        return [l for l in self.lanes(persona) if l["status"] in ("active", "failed")]

    # ---- effect ledger (ch. 08) --------------------------------------------------------------------
    @staticmethod
    def effect_id(name: str, arguments: dict) -> str:
        """The intended side effect, not the wording: same tool and same canonical arguments."""
        return hashlib.sha256(json.dumps([name, arguments], sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]

    def reserve(self, persona: str, effect: str, *, task: str = "", resource: str = "") -> str | None:
        """Reserve an effect before it happens. Returns the operation id, or None if it is already
        reserved (a duplicate or a retry whose first attempt may have landed: reconcile, do not repeat)."""
        self._who(persona)
        op = "op_" + uuid.uuid4().hex[:10]
        with self._lock, self._conn() as c:
            try:
                c.execute("insert into effects values(?,?,?,?,?,?,?,?)",
                          (persona, effect, op, task, resource, "reserved", "", self.clock()))
            except sqlite3.IntegrityError:
                return None
        return op

    def settle(self, persona: str, effect: str, status: str, evidence: str = "") -> None:
        """status: committed | failed | unknown (a timeout after submit is recorded, never guessed)."""
        self._who(persona)
        with self._lock, self._conn() as c:
            c.execute("update effects set status=?, evidence=? where persona=? and effect=?",
                      (status, evidence, persona, effect))

    def settle_prefix(self, persona: str, prefix: str, status: str, evidence: str = "") -> None:
        self._who(persona)
        if len(prefix) < 8:
            return
        with self._lock, self._conn() as c:
            c.execute("update effects set status=?, evidence=? where persona=? and effect like ? and status in "
                      "('reserved','unknown')", (status, evidence, persona, prefix + "%"))

    def effect(self, persona: str, effect: str) -> dict | None:
        self._who(persona)
        with self._conn() as c:
            r = c.execute("select * from effects where persona=? and effect=?", (persona, effect)).fetchone()
        return dict(r) if r else None

    # ---- verdicts and late correction (ch. 11) ------------------------------------------------------
    def verdict(self, persona: str, observation: str, *, role: str = "", task: str = "", requirement: str = "",
                evidence: str = "", severity: str = "medium", confidence: float = 0.5, correction: str = "") -> str:
        self._who(persona)
        vid = "v_" + uuid.uuid4().hex[:10]
        with self._lock, self._conn() as c:
            c.execute("insert into verdicts values(?,?,?,?,?,?,?,?,?,?,?,?,0)",
                      (vid, persona, role, task, requirement, observation, evidence, severity, confidence,
                       correction, "open", self.clock()))
        return vid

    def undelivered(self, persona: str) -> list[dict]:
        self._who(persona)
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "select * from verdicts where persona=? and delivered=0 order by ts", (persona,))]

    def mark_delivered(self, persona: str, ids: list[str]) -> None:
        self._who(persona)
        with self._lock, self._conn() as c:
            for i in ids:
                c.execute("update verdicts set delivered=1 where persona=? and id=?", (persona, i))

    def resolve_verdict(self, persona: str, vid: str, status: str = "resolved") -> None:
        self._who(persona)
        with self._lock, self._conn() as c:
            c.execute("update verdicts set status=? where persona=? and id=?", (status, persona, vid))

    # ---- durable tasks (ch. 13) --------------------------------------------------------------------
    def new_task(self, persona: str, goal: str = "") -> str:
        self._who(persona)
        tid = "task_" + uuid.uuid4().hex[:10]
        now = self.clock()
        with self._lock, self._conn() as c:
            c.execute("insert into tasks(id,persona,status,created,updated,cancelled,events,goal) values(?,?,?,?,?,0,'[]',?)",
                      (tid, persona, "running", now, now, goal))
        return tid

    HEARTBEAT = 120.0  # a running task nobody has touched for this long belongs to a worker that is gone

    def open_tasks(self, persona: str) -> list[dict]:
        """Tasks that are not finished or cancelled, whichever worker started them. A 'running' task whose worker
        stopped (restart, scale-to-zero) is reported as interrupted, with what it had done so far."""
        self._who(persona)
        now = self.clock()
        with self._conn() as c:
            rows = [dict(r) for r in c.execute(
                "select * from tasks where persona=? and status in ('running','interrupted','cancelling') order by created",
                (persona,))]
        for r in rows:
            r["events"] = json.loads(r["events"])
            if r["status"] == "running" and now - r["updated"] > self.HEARTBEAT:
                r["status"] = "interrupted"
        return rows

    # ---- unified cognitive memory with time (continuity directive) ----------------------------------
    KINDS = ("episodic", "semantic", "procedural", "commitment")

    def remember(self, persona: str, kind: str, content: str, *, subject: str = "", provenance: str = "",
                 task: str = "", due: float | None = None, valid_from: float | None = None) -> str:
        self._who(persona)
        if kind not in self.KINDS:
            raise StoreError(f"unknown memory kind {kind}")
        mid, now = "m_" + uuid.uuid4().hex[:8], self.clock()
        with self._lock, self._conn() as c:
            cur = c.execute("insert into memories values(?,?,?,?,?,?,?,NULL,?,NULL,?,?,NULL,?,'')",
                            (mid, persona, kind, subject, content, now, valid_from or now, "active", provenance, due, task))
            c.execute("insert into mem_fts(rowid, persona, subject, content) values(?,?,?,?)",
                      (cur.lastrowid, persona, subject or "", content))
        return mid

    def correct(self, persona: str, old: str, content: str, *, provenance: str = "") -> str:
        """New information corrects an earlier understanding without destroying it: the old entry stays, closed at
        this moment and linked to what replaced it."""
        self._who(persona)
        with self._conn() as c:
            r = c.execute("select * from memories where id=? and persona=? and status='active'", (old, persona)).fetchone()
        if not r:
            raise StoreError("nothing active by that id for this persona")
        new = self.remember(persona, r["kind"], content, subject=r["subject"] or "", provenance=provenance,
                            task=r["task"] or "", due=r["due"])
        with self._lock, self._conn() as c:
            c.execute("update memories set status='superseded', valid_until=? where id=?", (self.clock(), old))
            c.execute("update memories set supersedes=? where id=?", (old, new))
        return new

    def fulfil(self, persona: str, mid: str, evidence: str = "") -> None:
        """A promise becomes completed only when something shows it was."""
        self._who(persona)
        with self._lock, self._conn() as c:
            c.execute("update memories set status='fulfilled', done=?, evidence=? where id=? and persona=? and kind='commitment'",
                      (self.clock(), evidence, mid, persona))

    def memories(self, persona: str, *, kinds=None, status=("active",), since: float | None = None,
                 limit: int | None = None) -> list[dict]:
        """Filtered in the database (indexed), newest ``limit`` of them if asked, returned oldest first."""
        self._who(persona)
        q = "select * from memories where persona=? and status in (%s)" % ",".join("?" * len(status))
        args: list = [persona, *status]
        if kinds:
            q += " and kind in (%s)" % ",".join("?" * len(kinds))
            args += list(kinds)
        if since is not None:
            q += " and learned>=?"
            args.append(since)
        q += " order by learned desc" + (f" limit {int(limit)}" if limit else "")
        with self._conn() as c:
            rows = [dict(r) for r in c.execute(q, args)]
        return rows[::-1]

    def history(self, persona: str, mid: str) -> list[dict]:
        """An entry and everything it replaced, newest first: what was believed, and when."""
        self._who(persona)
        out, cur = [], mid
        with self._conn() as c:
            while cur:
                r = c.execute("select * from memories where id=? and persona=?", (cur, persona)).fetchone()
                if not r:
                    break
                out.append(dict(r))
                cur = r["supersedes"]
        return out

    @staticmethod
    def _words(text: str) -> set[str]:
        return {w[:5] for w in re.findall(r"[a-z0-9]{3,}", text.lower())}

    # ---- associative recall (the Embedder's vectors; persona-scoped like everything else) ------------
    def set_vector(self, persona: str, mid: str, vec: list[float]) -> None:
        import array
        self._who(persona)
        with self._lock, self._conn() as c:
            if c.execute("select 1 from memories where id=? and persona=?", (mid, persona)).fetchone():
                c.execute("insert or replace into mem_vec values(?,?,?,?)",
                          (persona, mid, len(vec), array.array("f", vec).tobytes()))

    def unembedded(self, persona: str, limit: int = 8) -> list[dict]:
        self._who(persona)
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "select m.* from memories m left join mem_vec v on v.id=m.id and v.persona=m.persona "
                "where m.persona=? and v.id is null order by m.learned desc limit ?", (persona, limit))]

    def similar(self, persona: str, qvec: list[float], k: int = 3, exclude: set | None = None,
                floor: float = 0.0) -> list[dict]:
        """Memories closest in meaning to ``qvec``, best first. A hit that has since been superseded is replaced by
        what superseded it (current), carrying the old understanding as ``was``; nothing of another persona is read."""
        import array
        self._who(persona)
        exclude = exclude or set()
        with self._conn() as c:
            rows = c.execute("select m.*, v.vec as vec from memories m join mem_vec v on v.id=m.id and v.persona=m.persona "
                             "where m.persona=?", (persona,)).fetchall()
            byid = {r["id"]: dict(r) for r in rows}
            succ = {r["supersedes"]: r["id"] for r in rows if r["supersedes"]}
        scored = []
        for r in byid.values():
            v = array.array("f")
            v.frombytes(r["vec"])
            sim = sum(a * b for a, b in zip(qvec, v))
            scored.append((sim, r))
        out, seen = [], set()
        for sim, r in sorted(scored, key=lambda x: -x[0]):
            if sim < floor or len(out) >= k:
                break
            cur, was = r, None
            while cur["status"] == "superseded" and cur["id"] in succ and succ[cur["id"]] in byid:
                was = was or cur["content"]
                cur = byid[succ[cur["id"]]]
            if cur["status"] not in ("active", "fulfilled") or cur["id"] in seen or cur["id"] in exclude:
                continue
            seen.add(cur["id"])
            d = {k2: v2 for k2, v2 in cur.items() if k2 != "vec"}
            d["sim"], d["was"] = sim, was
            out.append(d)
        return out

    def recall(self, persona: str, query: str, k: int = 5, half_life_days: float = 45.0) -> list[dict]:
        """What is relevant to this request, found through the full-text index (not by reading every memory):
        current entries ranked by relevance, recent ones a little ahead. Superseded entries are never returned
        as current, and another persona's memories are never candidates."""
        words = sorted({w for w in re.findall(r"[a-z0-9]{3,}", query.lower())})
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in words[:24])
        now = self.clock()
        with self._conn() as c:
            rows = [dict(r) for r in c.execute(
                "select m.*, bm25(mem_fts, 0.0, 2.0, 1.0) as rel from mem_fts join memories m on m.rowid = mem_fts.rowid "
                "where mem_fts match ? and mem_fts.persona = ? and m.persona = ? and m.status in ('active','fulfilled') "
                "order by rel limit 40", (match, persona, persona))] if self._fts_ok(c) else []
        ranked = []
        for m in rows:
            age_days = max(0.0, (now - m["learned"]) / 86400)
            ranked.append((-m["rel"] * (0.5 + 0.5 * math.exp(-age_days / half_life_days)), m))
        return [m for _, m in sorted(ranked, key=lambda x: -x[0])[:k]]

    @staticmethod
    def _fts_ok(c) -> bool:
        return bool(c.execute("select 1 from sqlite_master where name='mem_fts'").fetchone())

    def interaction_stats(self, persona: str) -> dict:
        """First, latest and count, from the index: the length of the history never costs a reply anything."""
        self._who(persona)
        with self._conn() as c:
            r = c.execute("select min(ts), max(ts), count(*) from interactions where persona=?", (persona,)).fetchone()
        return {"first": r[0], "last": r[1], "count": r[2]}

    def note_interaction(self, persona: str, session: str = "", task: str = "") -> None:
        self._who(persona)
        with self._lock, self._conn() as c:
            c.execute("insert into interactions values(?,?,?,?)", (persona, self.clock(), session, task))

    def interactions(self, persona: str) -> list[dict]:
        self._who(persona)
        with self._conn() as c:
            return [dict(r) for r in c.execute("select * from interactions where persona=? order by ts", (persona,))]

    def task_event(self, persona: str, tid: str, event: dict) -> None:
        self._who(persona)
        with self._lock, self._conn() as c:
            row = c.execute("select events from tasks where id=? and persona=?", (tid, persona)).fetchone()
            if row:
                evs = json.loads(row[0]) + [event]
                c.execute("update tasks set events=?, updated=? where id=?", (json.dumps(evs), self.clock(), tid))

    def pending_calls(self, persona: str, limit: int = 50) -> list[dict]:
        """Tool calls any lane issued that no client has been given yet, oldest first. They are read from the
        durable task events, so a call issued after its request's answer, or before a restart, is not lost."""
        self._who(persona)
        with self._conn() as c:
            rows = c.execute("select id, events from tasks where persona=? order by created desc limit ?",
                             (persona, limit)).fetchall()
        out = []
        for tid, events in reversed(rows):
            evs = json.loads(events)
            given = {e.get("effect") for e in evs if e.get("kind") == "tool_call_delivered"}
            for e in evs:
                if e.get("kind") == "tool_call" and isinstance(e.get("data"), dict) \
                        and e["data"].get("effect") not in given:
                    out.append({"task": tid, "call": e["data"]})
        return out

    def mark_calls_delivered(self, persona: str, calls: list[dict]) -> None:
        for c in calls:
            self.task_event(persona, c["task"], {"kind": "tool_call_delivered", "effect": c["call"].get("effect")})

    def touch_task(self, persona: str, tid: str) -> None:
        """A live flow proves it is alive; a quiet one is not mistaken for a dead one."""
        self._who(persona)
        with self._lock, self._conn() as c:
            c.execute("update tasks set updated=? where id=? and persona=? and status='running'",
                      (self.clock(), tid, persona))

    def recover(self, persona: str, alive: set | None = None) -> list[str]:
        """After a restart: a task still marked running whose worker stopped is recorded as interrupted (never
        done) and its open lanes as failed, so they remain unresolved responsibilities. Returns those task ids."""
        self._who(persona)
        now, gone = self.clock(), []
        with self._lock, self._conn() as c:
            for tid, upd in c.execute("select id, updated from tasks where persona=? and status='running'",
                                      (persona,)).fetchall():
                if (alive and tid in alive) or now - upd <= self.HEARTBEAT:
                    continue
                c.execute("update tasks set status='interrupted', updated=? where id=?", (now, tid))
                gone.append(tid)
            if gone:
                c.execute("update lanes set status='failed', finished=?, evidence='worker stopped before it finished' "
                          "where persona=? and status='active'", (now, persona))
        return gone

    def finish_task(self, persona: str, tid: str, status: str) -> None:
        self._who(persona)
        with self._lock, self._conn() as c:
            c.execute("update tasks set status=?, updated=? where id=? and persona=?", (status, self.clock(), tid, persona))

    def cancel_task(self, persona: str, tid: str) -> bool:
        self._who(persona)
        with self._lock, self._conn() as c:
            n = c.execute("update tasks set cancelled=1, status='cancelling', updated=? where id=? and persona=? "
                          "and status='running'", (self.clock(), tid, persona)).rowcount
        return bool(n)

    def task(self, persona: str, tid: str) -> dict | None:
        """Another persona's task id behaves as if it did not exist."""
        self._who(persona)
        with self._conn() as c:
            r = c.execute("select * from tasks where id=? and persona=?", (tid, persona)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["events"] = json.loads(d["events"])
        return d

    # ---- scored splitting decisions and training data (Adaptive Concurrency manual) -----------------
    def record_spawn(self, persona: str, task: str, record: dict, scored: dict, *, prompt: str, completion: str) -> str:
        """Keep the decision, its score, and the example that will train the responsible big R."""
        self._who(persona)
        did = "sd_" + uuid.uuid4().hex[:10]
        with self._lock, self._conn() as c:
            c.execute("insert into spawn_decisions values(?,?,?,?,?,?,?,?,?,?)",
                      (did, persona, task, record["big_r"], json.dumps(scored), scored["local"], scored["global"],
                       scored["reward"], None, self.clock()))
            c.execute("insert into training_examples values(?,?,?,?,?,?,?,?,NULL,?,?)",
                      (did, persona, "R", prompt, completion, scored["reward"], "spawn:" + task, self.clock(),
                       scored["local"], task))
        return did

    def rescore_task(self, persona: str, task: str, *, correct: bool, global_score: float | None = None) -> int:
        """An independent outcome (test result, labelled case) arrives: rescore that task's decisions."""
        from . import scoring
        self._who(persona)
        n = 0
        with self._lock, self._conn() as c:
            rows = c.execute("select id, record from spawn_decisions where persona=? and task=?", (persona, task)).fetchall()
            for r in rows:
                old = json.loads(r["record"])
                d = scoring.SpawnDecision(**old["decision"])
                new = scoring.score(d, correct=correct,
                                    global_score=(40.0 if correct else -40.0) if global_score is None else global_score)
                c.execute("update spawn_decisions set record=?, local=?, global_score=?, reward=?, correct=? where id=?",
                          (json.dumps(new), new["local"], new["global"], new["reward"], int(correct), r["id"]))
                c.execute("update training_examples set reward=?, local=? where id=?", (new["reward"], new["local"], r["id"]))
                n += 1
            g = (40.0 if correct else -40.0) if global_score is None else global_score
            for r in c.execute("select id, local from training_examples where persona=? and task=? and id like 'ls_%'",
                               (persona, task)).fetchall():
                c.execute("update training_examples set reward=? where id=?", (0.7 * r["local"] + 0.3 * g, r["id"]))
                n += 1
        return n

    def record_lesson(self, persona: str, task: str, role: str, scored: dict, *, prompt: str, completion: str) -> str:
        """One lobe's decision for this turn, its C score and its text: a training example for that role."""
        self._who(persona)
        lid = "ls_" + uuid.uuid4().hex[:10]
        with self._lock, self._conn() as c:
            c.execute("insert into training_examples values(?,?,?,?,?,?,?,?,NULL,?,?)",
                      (lid, persona, role, prompt, completion, scored["reward"], "turn:" + task, self.clock(),
                       scored["local"], task))
        return lid

    def roles_with_lessons(self, persona: str) -> list[str]:
        self._who(persona)
        with self._conn() as c:
            return [r[0] for r in c.execute(
                "select distinct role from training_examples where persona=? and used_in is null and reward != 0", (persona,))]

    def examples(self, persona: str, role: str = "R", *, only_unused: bool = False) -> list[dict]:
        self._who(persona)
        q = "select * from training_examples where persona=? and role=?" + (" and used_in is null" if only_unused else "")
        with self._conn() as c:
            return [dict(r) for r in c.execute(q + " order by ts", (persona, role))]

    def mark_used(self, persona: str, ids: list[str], version: str) -> None:
        self._who(persona)
        with self._lock, self._conn() as c:
            for i in ids:
                c.execute("update training_examples set used_in=? where persona=? and id=?", (version, persona, i))

    def spawn_decisions(self, persona: str, task: str = "") -> list[dict]:
        self._who(persona)
        with self._conn() as c:
            q = "select * from spawn_decisions where persona=?" + (" and task=?" if task else "")
            rows = c.execute(q, (persona, task) if task else (persona,)).fetchall()
        return [{**dict(r), "record": json.loads(r["record"])} for r in rows]
