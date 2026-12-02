import json

import httpx
import pytest

from synx.api import create_app
from synx.engine import Engine


@pytest.mark.asyncio
async def test_auth_stream_and_plain_answers_on_the_real_model(real):
    model, tok = real
    app = create_app(Engine(model), tok, keys={"k1": "alice"})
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
