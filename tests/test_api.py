import asyncio
import json

import httpx
import pytest

from synx.api import create_app
from synx.engine import Engine
from synx.store import Store


@pytest.mark.asyncio
async def test_auth_stream_and_plain_answers_on_the_real_model(real, tmp_path):
    model, tok = real
    app = create_app(Engine(model), tok, keys={"k1": "alice"}, store=Store(str(tmp_path / "m.db")))
    body = {"messages": [{"role": "user", "content": "What is two plus two? Answer in one short sentence."}],
            "max_tokens": 30}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=300) as http:
        assert (await http.post("/v1/chat/completions", json=body)).status_code == 401
        assert (await http.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer bad"})).status_code == 401
        ok = {"Authorization": "Bearer k1"}
        plain = await http.post("/v1/chat/completions", json=body, headers=ok)
        text = plain.json()["choices"][0]["message"]["content"]
        assert plain.status_code == 200 and "4" in text or "four" in text.lower()
        got = ""
        async with http.stream("POST", "/v1/chat/completions", json={**body, "stream": True}, headers=ok) as r:
            lines = [ln async for ln in r.aiter_lines() if ln.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        for ln in lines[1:-2]:
            got += json.loads(ln[6:])["choices"][0]["delta"].get("content", "")
        assert json.loads(lines[-2][6:])["choices"][0]["finish_reason"] == "stop"
        print("\nplain:", repr(text), "| streamed:", repr(got))
        assert got.strip()


@pytest.mark.asyncio
async def test_memory_tasks_and_isolation_through_the_api(real, tmp_path):
    """Manual ch. 10/13/16: durable record per persona, task lifecycle, nothing visible across keys."""
    model, tok = real
    db = str(tmp_path / "m.db")
    app = create_app(Engine(model), tok, keys={"ka": "alice", "kb": "bob"}, store=Store(db))
    A, B = {"Authorization": "Bearer ka"}, {"Authorization": "Bearer kb"}
    body = {"messages": [{"role": "user", "content": "Say the word pineapple."}], "max_tokens": 20}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=300) as http:
        r = await http.post("/v1/chat/completions", json=body, headers=A)
        tid = r.headers["x-synx-task"]
        for _ in range(600):  # the answer has been delivered; B, C and the learner finish on their own lifecycle
            if (await http.get(f"/v1/synx/tasks/{tid}", headers=A)).json()["status"] == "done":
                break
            await asyncio.sleep(0.5)
        assert (await http.get(f"/v1/synx/tasks/{tid}", headers=A)).json()["status"] == "done"
        assert (await http.get(f"/v1/synx/tasks/{tid}", headers=B)).status_code == 404          # not bob's
        assert (await http.post(f"/v1/synx/tasks/{tid}/cancel", headers=B)).status_code == 404
        mine = (await http.get("/v1/synx/boards/conversation", headers=A)).json()["entries"]
        assert [e["author"] for e in mine] == ["user", "L"] and "pineapple" in mine[0]["content"]
        assert (await http.get("/v1/synx/boards/conversation", headers=B)).json()["entries"] == []
        assert any(l["role"] == "L" for l in (await http.get("/v1/synx/lanes", headers=A)).json()["lanes"])
        assert (await http.get("/v1/synx/lanes", headers=B)).json()["lanes"] == []
        assert (await http.post("/v1/chat/completions", json={**body, "n": 2}, headers=A)).status_code == 400
    # restart: a fresh app over the same file still has alice's history
    app2 = create_app(Engine(model), tok, keys={"ka": "alice"}, store=Store(db))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://t") as http:
        assert len((await http.get("/v1/synx/boards/conversation", headers=A)).json()["entries"]) == 2


def test_no_memory_configured_is_loud(real, monkeypatch):
    model, tok = real
    monkeypatch.delenv("SYNX_DB", raising=False)
    with pytest.raises(Exception, match="SYNX_DB"):
        create_app(Engine(model), tok, keys={})


@pytest.mark.asyncio
async def test_responses_adapter_and_tool_result_round_trip(real, tmp_path):
    """Ch. 13: Responses adapter; a tool call goes out, the client's result comes back, the effect settles and
    execution resumes from the durable record."""
    model, tok = real
    st = Store(str(tmp_path / "m.db"))
    app = create_app(Engine(model), tok, keys={"ka": "alice"}, store=st)
    A = {"Authorization": "Bearer ka"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=600) as http:
        r = await http.post("/v1/responses", json={"input": "Say hello in one word.", "max_output_tokens": 15}, headers=A)
        out = r.json()
        assert r.status_code == 200 and out["output"][0]["content"][0]["text"].strip()
        assert (await http.post("/v1/responses", json={"input": "x", "previous_response_id": "r"}, headers=A)).status_code == 400
        assert (await http.post("/v1/responses", json={"input": [{"type": "reasoning"}]}, headers=A)).status_code == 400
        # a tool call that came out earlier is settled by the result the client sends back
        eff = st.effect_id("write_file", {"path": "a.txt"})
        assert st.reserve("alice", eff)
        st.append("alice", "blueprint", "write a.txt", author="B")
        call_id = "call_" + eff[:10]
        tools = [{"type": "function", "function": {"name": "write_file", "parameters": {}}}]
        msgs = [{"role": "user", "content": "write a.txt"}, {"role": "tool", "tool_call_id": call_id, "content": "ok, written"}]
        r2 = await http.post("/v1/chat/completions", json={"messages": msgs, "tools": tools, "max_tokens": 20}, headers=A)
        assert r2.status_code == 200
        assert st.effect("alice", eff)["status"] == "committed"
        lanes = (await http.get("/v1/synx/lanes", headers=A)).json()["lanes"]
        assert any("resumed" in (l["responsibility"] or "") for l in lanes)
