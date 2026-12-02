"""The external contract (manual chapter 13): a standard OpenAI-style chat endpoint. The API
authenticates and translates; it does not orchestrate the mind. One persona per key; hands of one
persona share, nothing crosses personas."""
from __future__ import annotations

import json
import os
import time
import uuid

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from .runtime import Mind


def keys_from_env() -> dict[str, str]:
    """SYNX_API_KEYS="key1:personaA,key2:personaB" -> {key: persona}."""
    pairs = [x for x in os.environ.get("SYNX_API_KEYS", "").split(",") if x]
    return {k: p for k, p in (x.split(":", 1) for x in pairs)}


def create_app(engine, tokenizer, keys: dict[str, str] | None = None) -> FastAPI:
    app = FastAPI(title="Synx")
    keys = keys if keys is not None else keys_from_env()
    minds: dict[str, Mind] = {}

    def persona_of(authorization: str | None) -> str:
        token = (authorization or "").removeprefix("Bearer ").strip()
        if token not in keys:
            raise HTTPException(status_code=401, detail="unknown key")
        return keys[token]

    def mind_for(persona: str) -> Mind:
        if persona not in minds:
            minds[persona] = Mind(engine, tokenizer, persona=persona)
        return minds[persona]

    @app.get("/v1/models")
    async def models(authorization: str | None = Header(default=None)):
        persona_of(authorization)
        return {"object": "list", "data": [{"id": "synx", "object": "model", "owned_by": "synx"}]}

    @app.post("/v1/chat/completions")
    async def chat(body: dict, authorization: str | None = Header(default=None)):
        persona = persona_of(authorization)
        messages, tools = body.get("messages") or [], body.get("tools") or None
        if not messages:
            raise HTTPException(status_code=400, detail="messages required")
        budget = int(body.get("max_tokens") or 200)
        mind, cid, created = mind_for(persona), "chatcmpl-" + uuid.uuid4().hex[:12], int(time.time())

        def chunk(delta, finish=None):
            return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": "synx",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        def tool_calls(calls):
            return [{"index": i, "id": "call_" + uuid.uuid4().hex[:10], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments", {}))}}
                    for i, c in enumerate(calls)]

        if body.get("stream"):
            async def sse():
                yield "data: " + json.dumps(chunk({"role": "assistant"})) + "\n\n"
                calls = []
                async for ev in mind.turn(messages, tools=tools, l_budget=budget):
                    if ev.kind == "token":
                        yield "data: " + json.dumps(chunk({"content": ev.data})) + "\n\n"
                    elif ev.kind == "done":
                        calls = ev.data["calls"]
                if calls:
                    yield "data: " + json.dumps(chunk({"tool_calls": tool_calls(calls)})) + "\n\n"
                yield "data: " + json.dumps(chunk({}, "tool_calls" if calls else "stop")) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")

        text, calls = "", []
        async for ev in mind.turn(messages, tools=tools, l_budget=budget):
            if ev.kind == "token":
                text += ev.data
            elif ev.kind == "done":
                calls = ev.data["calls"]
        message = {"role": "assistant", "content": text or None}
        if calls:
            message["tool_calls"] = tool_calls(calls)
        return JSONResponse({"id": cid, "object": "chat.completion", "created": created, "model": "synx",
                             "choices": [{"index": 0, "message": message,
                                          "finish_reason": "tool_calls" if calls else "stop"}]})

    return app
