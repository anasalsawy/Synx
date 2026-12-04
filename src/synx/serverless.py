"""RunPod load-balancer worker around the Synx API.

/ping answers 204 while the model loads and 200 once the API is ready. Memory (SQLite), adapters and model caches live
on the persistent volume, so a replaced worker is the same persona. Required: SYNX_API_KEYS (key:persona,...),
a mounted /runpod-volume. Optional: SYNX_MODEL (default Qwen/Qwen3-32B-FP8 text model), SYNX_EMBED_MODEL."""
from __future__ import annotations

import asyncio
import os
import pathlib
import sys
import traceback
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Response

VOLUME = pathlib.Path("/runpod-volume")


def _load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .api import create_app as api_app
    from .engine import Engine
    from .learning import Learner
    from .store import Store

    name = os.environ.get("SYNX_MODEL", "Qwen/Qwen3-32B-FP8")
    model = AutoModelForCausalLM.from_pretrained(name, dtype="auto", device_map="cuda").eval()
    tok = AutoTokenizer.from_pretrained(name)
    engine = Engine(model)
    learner = Learner(model, tok, os.environ.get("SYNX_LEARN_DIR", str(VOLUME / "adapters")), engine=engine)
    keys = dict(p.split(":", 1) for p in os.environ["SYNX_API_KEYS"].split(",") if ":" in p)
    app = api_app(engine, tok, keys=keys, store=Store(os.environ.get("SYNX_DB", str(VOLUME / "memory.db"))), learner=learner)
    from .embedder import Embedder
    Embedder().embed("warm up", query=True)  # recall is ready before the first request
    return app


def create_app():
    if not os.environ.get("SYNX_API_KEYS", "").strip():
        raise RuntimeError("SYNX_API_KEYS must be configured")
    if not os.path.ismount(VOLUME):
        raise RuntimeError("Persistent Runpod volume required for memory, adapters and model cache")
    os.environ.setdefault("HF_HOME", str(VOLUME / "hf-cache"))
    state: dict = {"app": None}

    @asynccontextmanager
    async def lifespan(app):
        async def initialize():
            try:
                state["app"] = await asyncio.to_thread(_load)
            except Exception:
                traceback.print_exc()
                sys.stderr.flush()
                os._exit(1)  # a failed load must not leave a billed GPU answering 204 forever

        task = asyncio.create_task(initialize())
        try:
            yield
        finally:
            task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/ping")
    async def ping():
        return Response(status_code=200 if state["app"] is not None else 204)

    class Router:
        async def __call__(self, scope, receive, send):
            if scope["type"] != "http" or scope.get("path") == "/ping":
                return await app(scope, receive, send)
            if state["app"] is None:
                return await Response(status_code=503)(scope, receive, send)
            return await state["app"](scope, receive, send)

    return Router()


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(create_app(), host="0.0.0.0", port=port, lifespan="on")


if __name__ == "__main__":
    main()
