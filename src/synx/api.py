"""The external contract (manual chapter 13): a standard OpenAI-style chat endpoint. The API
authenticates and translates; it does not orchestrate the mind. One persona per key; hands of one
persona share, nothing crosses personas."""
from __future__ import annotations

import asyncio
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


def _goal(messages: list[dict]) -> str:
    """What the person asked, kept with the task so another session can pick it up."""
    last = next((m for m in reversed(messages) if m.get("role") == "user"), None)
    c = (last or {}).get("content") or ""
    return (c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict)))[:500]


def create_app(engine, tokenizer, keys: dict[str, str] | None = None, store: Store | None = None,
               learner=None) -> FastAPI:
    app = FastAPI(title="Synx")
    store = store if store is not None else Store.from_env()  # no memory configured -> fails loudly at start
    keys = keys if keys is not None else keys_from_env()
    minds: dict[str, Mind] = {}

    learning_now: set[str] = set()

    async def learn(persona: str) -> None:
        """After the response is done: the turn's scored decisions update the adapters, behind the gate. Off the
        serving path: it starts only when no turn is being served, runs in a thread, stops between roles if a turn
        arrives, and one run per persona at a time takes every lesson waiting."""
        if learner is None or persona in learning_now:
            return
        learning_now.add(persona)
        try:
            while True:
                while engine.active_turns:
                    await asyncio.sleep(0.05)
                done = await asyncio.to_thread(learner.after_turn, persona, store, lambda: not engine.active_turns)
                if done is None or not engine.active_turns:
                    break
        finally:
            learning_now.discard(persona)

    def persona_of(authorization: str | None) -> str:
        token = (authorization or "").removeprefix("Bearer ").strip()
        if token not in keys:
            raise HTTPException(status_code=401, detail="unknown key")
        return keys[token]

    def mind_for(persona: str) -> Mind:
        if persona not in minds:
            if learner is not None:
                learner.restore(persona)  # what this persona's roles had learned survives a restart
            store.recover(persona)  # work a stopped worker left half-done is recorded as interrupted, not done
            m = minds[persona] = Mind(engine, tokenizer, persona=persona, store=store)
            m.on_finish = lambda _tid, p=persona: asyncio.ensure_future(learn(p))  # the learner wakes when a flow ends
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

    def items_to_messages(body: dict) -> list[dict]:
        msgs = []
        if body.get("instructions"):
            msgs.append({"role": "system", "content": body["instructions"]})
        inp = body.get("input")
        if isinstance(inp, str):
            msgs.append({"role": "user", "content": inp})
        for it in inp if isinstance(inp, list) else []:
            kind = it.get("type", "message")
            if kind == "message":
                c = it.get("content")
                if isinstance(c, list):
                    c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
                msgs.append({"role": it.get("role", "user"), "content": c or ""})
            elif kind == "function_call_output":
                msgs.append({"role": "tool", "tool_call_id": it.get("call_id", ""), "content": str(it.get("output", ""))})
            else:
                raise HTTPException(status_code=400, detail=f"input item type {kind} is not supported")
        return msgs

    @app.post("/v1/responses")
    async def responses(body: dict, authorization: str | None = Header(default=None)):
        persona = persona_of(authorization)
        for k in ("previous_response_id", "background"):
            if body.get(k):
                raise HTTPException(status_code=400, detail=f"{k} is not supported")
        messages = items_to_messages(body)
        if not messages:
            raise HTTPException(status_code=400, detail="input required")
        tools = [{"type": "function", "function": {"name": t.get("name"), "parameters": t.get("parameters", {})}}
                 for t in body.get("tools") or [] if t.get("type") == "function"] or None
        tid, rid = store.new_task(persona, _goal(messages)), "resp_" + uuid.uuid4().hex[:12]
        mind = mind_for(persona)

        async def run():
            agen = mind.turn(messages, tools=tools, l_budget=int(body.get("max_output_tokens") or 200), task=tid)
            async for ev in agen:
                yield ev

        def output(text, calls):
            out = [{"type": "message", "id": "msg_" + rid[5:], "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": text}]}] if text else []
            out += [{"type": "function_call", "id": "fc_" + c["effect"][:10], "call_id": "call_" + c["effect"][:10],
                     "name": c["name"], "arguments": json.dumps(c.get("arguments", {})), "status": "completed"}
                    for c in calls]
            return out

        if body.get("stream"):
            async def sse():
                def e(name, data):
                    return f"event: {name}\ndata: " + json.dumps({"type": name, **data}) + "\n\n"
                yield e("response.created", {"response": {"id": rid, "status": "in_progress"}})
                text, calls = "", []
                async for ev in run():
                    if ev.kind == "token":
                        text += ev.data
                        yield e("response.output_text.delta", {"delta": ev.data})
                    elif ev.kind == "done":
                        calls = ev.data["calls"]
                yield e("response.completed", {"response": {"id": rid, "status": "completed", "output": output(text, calls)}})
            return StreamingResponse(sse(), media_type="text/event-stream", headers={"x-synx-task": tid})
        text, calls = "", []
        async for ev in run():
            if ev.kind == "token":
                text += ev.data
            elif ev.kind == "done":
                calls = ev.data["calls"]
        return JSONResponse(headers={"x-synx-task": tid}, content={
            "id": rid, "object": "response", "status": "completed", "model": "synx", "output": output(text, calls)})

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
        tid = store.new_task(persona, _goal(messages))
        mind, cid, created = mind_for(persona), "chatcmpl-" + uuid.uuid4().hex[:12], int(time.time())

        def chunk(delta, finish=None):
            return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": "synx",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        def tool_calls(calls):
            return [{"index": i, "id": "call_" + c.get("effect", uuid.uuid4().hex)[:10], "type": "function",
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
        message = {"role": "assistant", "content": text or None}
        if calls:
            message["tool_calls"] = tool_calls(calls)
        return JSONResponse(headers={"x-synx-task": tid}, content={"id": cid, "object": "chat.completion", "created": created, "model": "synx",
                             "choices": [{"index": 0, "message": message,
                                          "finish_reason": "tool_calls" if calls else "stop"}]})

    return app
