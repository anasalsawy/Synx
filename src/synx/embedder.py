"""The Embedder: semantic indexing and relevance matching for B's recall.

A real embedding model (default Qwen/Qwen3-Embedding-0.6B, or the path in SYNX_EMBED_MODEL), loaded once beside the
persona's model. Closeness is cosine over its vectors: it follows meaning and association, not shared words. There
is no silent fallback to a lexical stand-in: if the model cannot be loaded, recall says so."""
from __future__ import annotations

import os

import torch

QUERY = "Instruct: Given what is being thought about, retrieve remembered facts that are relevant to it\nQuery: "


class Embedder:
    def __init__(self, engine=None, tokenizer=None, *, name: str | None = None, max_tokens: int = 160) -> None:
        self.name = name or os.environ.get("SYNX_EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
        self.max_tokens, self.engine = max_tokens, engine
        self._tok = self._model = None

    _shared: dict = {}  # one loaded embedding model per process, however many minds use it

    def _load(self) -> None:
        if self._model is None:
            if self.name not in Embedder._shared:
                from transformers import AutoModel, AutoTokenizer
                tok = AutoTokenizer.from_pretrained(self.name, padding_side="left")
                model = AutoModel.from_pretrained(self.name, dtype=torch.bfloat16).eval()
                if torch.cuda.is_available():
                    model = model.cuda()
                for p in model.parameters():
                    p.requires_grad_(False)
                Embedder._shared[self.name] = (tok, model)
            self._tok, self._model = Embedder._shared[self.name]

    @torch.no_grad()
    def embed(self, text: str, *, query: bool = False) -> list[float]:
        self._load()
        enc = self._tok((QUERY if query else "") + text, return_tensors="pt", truncation=True, max_length=self.max_tokens)
        enc = {k: v.to(self._model.device) for k, v in enc.items()}
        h = self._model(**enc).last_hidden_state[:, -1]            # last-token pooling, as the model was trained
        return torch.nn.functional.normalize(h.float(), dim=-1)[0].tolist()

    async def aembed(self, text: str, *, query: bool = False) -> list[float]:
        """On the engine's own compute, in turn with the hands: one short pass."""
        if self.engine is None:
            return self.embed(text, query=query)
        return await self.engine.run(lambda: self.embed(text, query=query))
