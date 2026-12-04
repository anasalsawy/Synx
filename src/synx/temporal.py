"""Temporal cognition (continuity directive, section 4): the mind's sense of time, built from its own durable
record and its own clock, not from a timestamp pasted into a prompt.

``brief`` turns the persona's memory, tasks, commitments and history into the passage of time the mind lives
in: how long it has known the person, how long since they last spoke, how old each task and promise is, what is
overdue, and which things it learned long enough ago that they may have changed. Nothing is invented for periods
of inactivity: elapsed time is arithmetic over what was actually recorded.
"""
from __future__ import annotations

import datetime as dt
import re

STALE_DAYS = 30.0  # a fact this old may no longer be true


def humanize(seconds: float) -> str:
    s = abs(seconds)
    for unit, size in (("year", 365 * 86400), ("month", 30 * 86400), ("week", 7 * 86400), ("day", 86400),
                       ("hour", 3600), ("minute", 60)):
        if s >= size:
            n = int(s // size)
            return f"{n} {unit}{'s' if n != 1 else ''}"
    return "moments"


def parse_due(text: str, now: float, tz: dt.timezone) -> float | None:
    """'+2d', '+36h', '2026-12-10' or '2026-12-10 14:00' (local) -> a timestamp, or None."""
    text = (text or "").strip()
    m = re.fullmatch(r"\+(\d+)\s*([dhmw])", text)
    if m:
        return now + int(m.group(1)) * {"m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}[m.group(2)]
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(text, fmt).replace(tzinfo=tz).timestamp()
        except ValueError:
            pass
    return None


def local(ts: float, tz: dt.timezone) -> str:
    return dt.datetime.fromtimestamp(ts, tz).strftime("%A %Y-%m-%d %H:%M")


def brief(store, persona: str, request: str = "", *, tz: dt.timezone = dt.timezone.utc, recall_k: int = 3, exclude: str = "") -> str:
    """One account of time and memory for the whole mind (it goes into the shared conversation that every lobe reads)."""
    now = store.clock()
    lines = [f"It is now {local(now, tz)} ({tz.tzname(None) or 'UTC'})."]
    hist = store.interaction_stats(persona)
    if hist["count"]:
        lines.append(f"You have known this person for {humanize(now - hist['first'])} "
                     f"({hist['count']} exchanges); they last spoke {humanize(now - hist['last'])} ago.")
    else:
        lines.append("This is your first exchange with this person.")
    tasks = store.open_tasks(persona)
    for t in tasks:
        if t['id'] == exclude:  # this request's own task is not 'other work under way'
            continue
        done = [e for e in t["events"] if e.get("kind") in ("tool_call", "lane", "call")]
        lines.append(f"Unfinished task {t['id']} ({t['status']}{'; its own lanes carry on without you' if t['status'] == 'running' else ''}), begun {humanize(now - t['created'])} ago, last activity "
                     f"{humanize(now - t['updated'])} ago: {t.get('goal') or 'goal not recorded'} "
                     f"[{len(done)} steps recorded; do not repeat what is already done]")
    promises = store.memories(persona, kinds=("commitment",), status=("active",))
    # what is most overdue comes first, then what is due soonest, then promises with no date
    for c in sorted(promises, key=lambda c: (c["due"] is None, c["due"] or 0.0)):
        if c["due"] is None:
            lines.append(f"Open promise [{c['id']}], made {humanize(now - c['learned'])} ago: {c['content']}")
        elif c["due"] < now:
            lines.append(f"OVERDUE promise [{c['id']}], due {humanize(now - c['due'])} ago: {c['content']}")
        else:
            lines.append(f"Promise [{c['id']}] due in {humanize(c['due'] - now)}: {c['content']}")
    for c in store.memories(persona, kinds=("commitment",), status=("fulfilled",))[-3:]:
        lines.append(f"Kept promise [{c['id']}], completed {humanize(now - c['done'])} ago: {c['content']}")
    shown = store.recall(persona, request, k=recall_k) if (request and recall_k) else []
    for m in shown:
        if m["kind"] == "commitment":
            continue
        age = now - m["learned"]
        flag = " (learned long ago; may have changed, check before relying on it)" if (
            m["kind"] == "semantic" and age > STALE_DAYS * 86400) else ""
        lines.append(f"Remembered [{m['id']}] ({m['kind']}, learned {humanize(age)} ago): {m['content']}{flag}")
    episodes = [e for e in store.memories(persona, kinds=("episodic",), limit=2) if e not in shown] if recall_k else []
    if episodes:
        lines.append("Recent experiences, oldest first: " + " | ".join(
            f"{humanize(now - e['learned'])} ago: {e['content']}" for e in episodes))
    clip = lambda t: t if len(t) <= 220 else t[:217] + "..."
    return "\n".join(clip(x) for x in lines)
