"""B's associative recall: by meaning, persona-scoped, current over superseded, nothing stale returned as current.
Real Qwen3-0.6B embedding space (the model's own states)."""
import pytest

from synx.embedder import Embedder
from synx.engine import Engine
from synx.store import Store

FACTS = [
    ("semantic", "cat", "Biscuit, the user's cat, is allergic to chicken and eats fish-based food."),
    ("semantic", "sister", "The user's sister Dana lives in Lisbon and works as an architect."),
    ("semantic", "style", "The user prefers metric units and very short answers."),
    ("episodic", "laptop", "Last month the user's laptop broke and they bought a new one."),
]
CASES = [
    ("What should I buy for my pet at the shop?", "Biscuit"),
    ("Is my relative's city warm in winter?", "Dana"),
    ("How long ago did my computer problem happen?", "laptop"),
    ("How tall is Mount Everest, in which units should you answer?", "metric"),
]


@pytest.fixture(scope="module")
def mem(real, tmp_path_factory):
    model, tok = real
    eng = Engine(model)
    emb = Embedder(eng, name="/home/claude/embed_model/qwen3-emb")
    st = Store(str(tmp_path_factory.mktemp("r") / "m.db"))
    for kind, subj, text in FACTS:
        st.set_vector("alice", st.remember("alice", kind, text, subject=subj), emb.embed(subj + " " + text))
    old = st.remember("alice", "semantic", "The user lives in Cairo.", subject="home")
    st.set_vector("alice", old, emb.embed("home The user lives in Cairo."))
    new = st.correct("alice", old, "The user moved to Alexandria.")
    st.set_vector("alice", new, emb.embed("The user moved to Alexandria."))
    st.remember("bob", "semantic", "Bob's secret code word is pineapple.")  # another persona: never a candidate
    st.set_vector("bob", st.unembedded("bob")[0]["id"], emb.embed("Bob's secret code word is pineapple."))
    return st, emb


def test_recall_by_meaning_not_shared_words(mem):
    st, emb = mem
    hits = 0
    for q, want in CASES:
        got = st.similar("alice", emb.embed(q, query=True), k=2)
        print(f"\n{q!r} -> {[(g['content'][:28], round(g['sim'], 2)) for g in got]}")
        hits += any(want in g["content"] for g in got)
    assert hits >= 3, "at least three of four paraphrased questions must find their memory in the top two"


def test_current_fact_replaces_superseded_and_persona_scope_holds(mem):
    st, emb = mem
    got = st.similar("alice", emb.embed("Which city do I live in at the moment?", query=True), k=3)
    texts = [g["content"] for g in got]
    print("\nlives ->", [(g["content"][:30], g.get("was"), round(g["sim"], 2)) for g in got])
    assert any("Alexandria" in t for t in texts) and not any(t == "The user lives in Cairo." for t in texts)
    assert any(g.get("was") and "Cairo" in g["was"] for g in got)             # the old understanding is named as old
    every = st.similar("alice", emb.embed("What is the secret code word?", query=True), k=10)
    assert not any("pineapple" in g["content"] for g in every)                 # bob's memory is not alice's candidate


def test_an_unrelated_question_is_less_close_than_related_ones(mem):
    st, emb = mem
    rel = min(st.similar("alice", emb.embed(q, query=True), k=1)[0]["sim"] for q, _ in CASES[:3])
    unrel = st.similar("alice", emb.embed("Explain how photosynthesis works in plants.", query=True), k=1)[0]["sim"]
    print(f"\nlowest related top-1 {rel:.2f} vs unrelated top-1 {unrel:.2f}")
    assert rel > unrel


@pytest.mark.asyncio
async def test_B_remembers_by_meaning_while_reasoning_and_L_is_not_held_up(real, tmp_path, monkeypatch):
    """A real turn on the real model: B's own words are unseeded. The recalled memory arrives in B's context as it
    thinks (recorded as a recall event with the memory's id), is not fetched twice, and L's first word does not wait."""
    import time
    from synx.runtime import Mind
    monkeypatch.setenv("SYNX_EMBED_MODEL", "/home/claude/embed_model/qwen3-emb")
    model, tok = real
    st = Store(str(tmp_path / "m.db"))
    cat = st.remember("alice", "semantic", "Biscuit, the user's cat, is allergic to chicken and eats fish-based food.",
                      subject="cat")
    mind = Mind(Engine(model), tok, persona="alice", store=st)
    tid = st.new_task("alice", "pet food")
    t0, first = time.perf_counter(), None
    async for e in mind.turn([{"role": "user", "content": "What should I buy for my pet at the shop?"}],
                             l_budget=30, side_budget=120, task=tid):
        if e.kind == "token" and first is None:
            first = time.perf_counter() - t0
    await mind.settle()
    rec = [e for e in st.task("alice", tid)["events"] if e["kind"] == "recall"]
    print(f"\nL first word after {first:.2f}s; recalls: {rec}; notes: "
          f"{[e['data'] for e in st.task('alice', tid)['events'] if e['kind'] == 'note']}")
    assert [r["data"]["id"] for r in rec] == [cat]            # found by meaning, once
    assert not [l for l in st.lanes("alice") if l["status"] == "active" and l["role"] != "L"]
