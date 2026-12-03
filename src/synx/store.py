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
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)
            cols = {r[1] for r in c.execute("pragma table_info(training_examples)")}
            for col, typ in (("local", "real"), ("task", "text")):  # databases from before lessons for every role
                if col not in cols:
                    c.execute(f"alter table training_examples add column {col} {typ}")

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
                          (persona, scope, board, seq, author, ref, time.time(), content, provenance, supersedes))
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
                       json.dumps(permissions or []), reason, "active", time.time(), None, ""))

    def finish_lane(self, persona: str, lane: str, status: str, evidence: str = "") -> None:
        """status: done | failed | waived. A failed lane stays an unresolved responsibility."""
        self._who(persona)
        with self._lock, self._conn() as c:
            c.execute("update lanes set status=?, finished=?, evidence=? where persona=? and lane=?",
                      (status, time.time(), evidence, persona, lane))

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
                          (persona, effect, op, task, resource, "reserved", "", time.time()))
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
                       correction, "open", time.time()))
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
    def new_task(self, persona: str) -> str:
        self._who(persona)
        tid = "task_" + uuid.uuid4().hex[:10]
        now = time.time()
        with self._lock, self._conn() as c:
            c.execute("insert into tasks values(?,?,?,?,?,0,'[]')", (tid, persona, "running", now, now))
        return tid

    def task_event(self, persona: str, tid: str, event: dict) -> None:
        self._who(persona)
        with self._lock, self._conn() as c:
            row = c.execute("select events from tasks where id=? and persona=?", (tid, persona)).fetchone()
            if row:
                evs = json.loads(row[0]) + [event]
                c.execute("update tasks set events=?, updated=? where id=?", (json.dumps(evs), time.time(), tid))

    def finish_task(self, persona: str, tid: str, status: str) -> None:
        self._who(persona)
        with self._lock, self._conn() as c:
            c.execute("update tasks set status=?, updated=? where id=? and persona=?", (status, time.time(), tid, persona))

    def cancel_task(self, persona: str, tid: str) -> bool:
        self._who(persona)
        with self._lock, self._conn() as c:
            n = c.execute("update tasks set cancelled=1, status='cancelling', updated=? where id=? and persona=? "
                          "and status='running'", (time.time(), tid, persona)).rowcount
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
                       scored["reward"], None, time.time()))
            c.execute("insert into training_examples values(?,?,?,?,?,?,?,?,NULL,?,?)",
                      (did, persona, "R", prompt, completion, scored["reward"], "spawn:" + task, time.time(),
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
                      (lid, persona, role, prompt, completion, scored["reward"], "turn:" + task, time.time(),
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
