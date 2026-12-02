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
from .store import Store


def keys_from_env() -> dict[str, str]:
    """SYNX_API_KEYS="key1:personaA,key2:personaB" -> {key: persona}."""
    pairs = [x for x in os.environ.get("SYNX_API_KEYS", "").split(",") if x]
    return {k: p for k, p in (x.split(":", 1) for x in pairs)}


def create_app(engine, tokenizer, keys: dict[str, str] | None = None, store: Store | None = None) -> FastAPI:
    app = FastAPI(title="Synx")
    store = store if store is not None else Store.from_env()  # no memory configured -> fails loudly at start
    keys = keys if keys is not None else keys_from_env()
    minds: dict[str, Mind] = {}

    def persona_of(authorization: str | None) -> str:
        token = (authorization or "").removeprefix("Bearer ").strip()
        if token not in keys:
            raise HTTPException(status_code=401, detail="unknown key")
        return keys[token]

    def mind_for(persona: str) -> Mind:
        if persona not in minds:
            minds[persona] = Mind(engine, tokenizer, persona=persona, store=store)
        return minds[persona]

    @app.get("/health")
    async def health():
        return {"ok": True, "memory": store.path, "personas": len(set(keys.values()))}

    @app.get("/v1/synx/tasks/{tid}")
    async def task(tid: str, authorization: str | None = Header(default=None)):
        t = store.task(persona_of(authorization), tid)
        if not t:
            raise HTTPException(status_code=404, detail="no such task")
        return t

    @app.post("/v1/synx/tasks/{tid}/cancel")
    async def cancel(tid: str, authorization: str | None = Header(default=None)):
        if not store.cancel_task(persona_of(authorization), tid):
            raise HTTPException(status_code=404, detail="no running task")
        return {"id": tid, "status": "cancelling"}

    @app.get("/v1/synx/boards/{board}")
    async def board(board: str, scope: str = "personal", after: int = 0, authorization: str | None = Header(default=None)):
        try:
            return {"entries": store.snapshot(persona_of(authorization), board, scope=scope, after=after)}
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/v1/synx/lanes")
    async def lanes(authorization: str | None = Header(default=None)):
        return {"lanes": store.lanes(persona_of(authorization))}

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
        if int(body.get("n") or 1) != 1:
            raise HTTPException(status_code=400, detail="n other than 1 is not supported")  # stated, not faked
        budget = int(body.get("max_tokens") or 200)
        tid = store.new_task(persona)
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
                async for ev in mind.turn(messages, tools=tools, l_budget=budget, task=tid):
                    if ev.kind == "token":
                        yield "data: " + json.dumps(chunk({"content": ev.data})) + "\n\n"
                    elif ev.kind == "done":
                        calls = ev.data["calls"]
                    elif ev.kind in ("lane", "objection", "tool_call", "note"):
                        store.task_event(persona, tid, {"kind": ev.kind, "data": ev.data, "hand": ev.hand})
                store.finish_task(persona, tid, "done")
                if calls:
                    yield "data: " + json.dumps(chunk({"tool_calls": tool_calls(calls)})) + "\n\n"
                yield "data: " + json.dumps(chunk({}, "tool_calls" if calls else "stop")) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream", headers={"x-synx-task": tid})

        text, calls = "", []
        async for ev in mind.turn(messages, tools=tools, l_budget=budget, task=tid):
            if ev.kind == "token":
                text += ev.data
            elif ev.kind == "done":
                calls = ev.data["calls"]
            elif ev.kind in ("lane", "objection", "tool_call", "note"):
                store.task_event(persona, tid, {"kind": ev.kind, "data": ev.data, "hand": ev.hand})
        store.finish_task(persona, tid, "done")
        message = {"role": "assistant", "content": text or None}
        if calls:
            message["tool_calls"] = tool_calls(calls)
        return JSONResponse(headers={"x-synx-task": tid}, content={"id": cid, "object": "chat.completion", "created": created, "model": "synx",
                             "choices": [{"index": 0, "message": message,
                                          "finish_reason": "tool_calls" if calls else "stop"}]})

    return app
