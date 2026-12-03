"""The shared mind's compute: several hands (lanes) run one model together and share two ways.

Written for Qwen3 decoder models, from the model's own layers. Each hand keeps its own keys and
values per layer and its own token positions. At every layer, a hand's attention reads

  1. its own keys and values (causal, as the model normally does),
  2. attention sharing: the keys and values of every token that every other hand of the same persona
     has *written* (role prompts stay private), placed in the positions just before the reader's
     new tokens, as context that came before them;
  3. activation sharing: for every hand whose route into this one exists (policy.can_inject), that
     hand's most recent SLOTS positions at this layer (its keys and values for its latest tokens, which are
     the projections of its layer-input states), written as reserved positions in front of the reader's
     new tokens (the original Sync design: the sender's latest states sit in the receiver's slot positions
     at every layer; the receiver's own tokens are never changed). Nothing is recomputed for a receiver. Full
     strength: there is no gate, scale or mixing weight, and nothing is ever blended into a hand's
     own hidden states. A hand with no route into it gets no slots.

Nobody waits for anybody: a hand reads whatever its peers have computed so far.
"""
from __future__ import annotations

import concurrent.futures
import threading
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from . import policy

SLOTS = 4  # how many of a sender's latest states are written into a receiver's slots, per layer


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


@dataclass
class Hand:
    name: str
    ident: policy.Ident
    ids: list = field(default_factory=list)       # every token this hand holds, prompt first
    prompt_len: int = 0                            # leading tokens that are role prompt (private)
    stop: bool = False                             # the turn ended: stop reading a prompt
    kb: list = field(default_factory=list)         # per layer: the buffer K and V live in (appended in place)
    vb: list = field(default_factory=list)
    kr: list = field(default_factory=list)         # per layer: the prompt's keys already rotated (they never move)
    K: list = field(default_factory=list)          # per layer [n_kv, N, d], unrotated
    V: list = field(default_factory=list)

    @property
    def written(self) -> list:
        return self.ids[self.prompt_len:]


class Engine:
    def __init__(self, model, *, attention: bool = True, activation: bool = True) -> None:
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        lm = model.model
        self.lm, self.layers = lm, list(lm.layers)
        cfg = model.config
        self.n_heads, self.n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.d = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.attention, self.activation = attention, activation  # channel switches (tests use them)
        self.hands: dict[str, Hand] = {}
        self.adapters: dict = {}
        # All model compute of this engine runs in one place. On a GPU: one worker thread (kernels are queued
        # asynchronously, so the event loop stays free). On a CPU: inline on the loop's own thread, because the
        # CPU kernels are the work and a worker thread measured ~50% slower per step on this 2-core box (a second
        # OpenMP team); a step is a few hundred ms and chunks yield to the loop between calls.
        on_cpu = next(model.parameters()).device.type == "cpu"
        self.compute = None if on_cpu else concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="synx-compute")
        self.active_turns = 0  # turns being served right now: background work yields to them
        self._prefix: list = []  # (tokens, adapter id, K per layer, V per layer) of conversations already read
        self.lock = threading.RLock()

    # ---- hands --------------------------------------------------------------------------------
    def add_hand(self, name: str, ident: policy.Ident) -> Hand:
        with self.lock:
            if name in self.hands:
                raise ValueError(f"hand {name!r} exists")
            n = len(self.layers)
            h = Hand(name, ident, K=[None] * n, V=[None] * n, kb=[None] * n, vb=[None] * n, kr=[None] * n)
            self.hands[name] = h
            return h

    def remove_hand(self, name: str) -> None:
        with self.lock:
            self.hands.pop(name, None)

    def peer_positions(self, hand: Hand, peer: Hand, pos0: int, m: int) -> torch.Tensor:
        """Where a peer's m written tokens sit for ``hand``: just before its new tokens."""
        return pos0 - m + torch.arange(m)

    def _append(self, hand: Hand, li: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Add new keys/values to a hand's cache in place (amortised growth), instead of copying the whole
        cache every step. ``hand.K[li]`` stays a view of exactly the tokens held; a prefix borrowed from another
        hand is copied into this hand's own buffer on first append, never written through."""
        n = 0 if hand.K[li] is None else hand.K[li].shape[1]
        T = k.shape[1]
        if hand.kb[li] is None or n + T > hand.kb[li].shape[1]:
            cap = max(256, 2 * (n + T))
            nk, nv = k.new_empty(self.n_kv, cap, self.d), v.new_empty(self.n_kv, cap, self.d)
            if n:
                nk[:, :n], nv[:, :n] = hand.K[li], hand.V[li]
            hand.kb[li], hand.vb[li] = nk, nv
        hand.kb[li][:, n:n + T], hand.vb[li][:, n:n + T] = k, v
        hand.K[li], hand.V[li] = hand.kb[li][:, :n + T], hand.vb[li][:, :n + T]

    # ---- one forward over new tokens of one hand ----------------------------------------------
    def _rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        cos, sin = self.lm.rotary_emb(x, positions[None, :])  # [1, N, d]
        return x * cos.to(x.dtype) + _rotate_half(x) * sin.to(x.dtype)

    @torch.no_grad()
    # ---- role adapters (ch. 12): one LoRA per (persona, lobe), selected per hand ----------------------------
    def set_adapter(self, persona: str, lobe: str, st: dict | None, meta: dict | None = None) -> None:
        """Install or clear the adapter for one persona's role in one locked swap: a step sees the old version
        or the new one, never a mixture. Other personas' and other roles' hands never see it."""
        with self.lock:
            if st is None:
                self.adapters.pop((persona, lobe), None)
            else:
                self.adapters[(persona, lobe)] = (st, meta["alpha"] / meta["rank"])

    def _lora(self, hand, li: int, which: str, x):
        ad = self.adapters.get((hand.ident.persona, hand.ident.lobe))
        if not ad:
            return 0
        st, scale = ad
        a, b = st[str(li * 2 + (0 if which == "q" else 1))]
        return scale * ((x @ a.T.to(x.dtype)) @ b.T.to(x.dtype))

    def _lora_rows(self, hands, li: int, which: str, h):
        rows = [self._lora(hd, li, which, h[i]) for i, hd in enumerate(hands)]
        have = [r for r in rows if not isinstance(r, int)]
        if not have:
            return 0
        z = torch.zeros_like(have[0])
        return torch.stack([z if isinstance(r, int) else r for r in rows])

    def forward(self, hand: Hand, ids: list, *, prompt_len: int | None = None) -> torch.Tensor:
        """Run ``ids`` as the next tokens of ``hand``; returns the logits after the last one.

        ``prompt_len`` (first call only): how many leading tokens are role prompt, private to this hand.

        Layout, as one sequence, in the reader's own view (the Hogwild arrangement):
            [prompt up to its last token] [peers' written words] [last prompt token] [own written words]
        so the last prompt token and everything written after it read the peers, while earlier prompt
        tokens do not (a peer's words sit after them). Keys are stored unrotated, so every step places
        them freshly as the peers' amount of writing grows.
        """
        with self.lock:
            if prompt_len is not None and not hand.ids:
                hand.prompt_len = prompt_len
            T = len(ids)
            n0 = len(hand.ids)
            t0 = max(hand.prompt_len - 1, 0)  # index of the first token that reads peers
            peers = ([p for p in self.hands.values() if p is not hand and policy.can_attend(hand.ident, p.ident)]
                     if self.attention else [])
            peers = [p for p in peers if len(p.ids) > p.prompt_len]
            senders = ([p for p in self.hands.values() if p is not hand and policy.can_inject(p.ident, hand.ident)]
                       if self.activation else [])
            M = sum(len(p.ids) - p.prompt_len for p in peers)
            idx = torch.arange(n0, n0 + T)
            q_pos = idx + M * (idx >= t0)
            reads = (idx >= t0)[:, None]  # which of the new tokens read peers and slots
            x = self.lm.embed_tokens(torch.tensor([ids]))
            for li, layer in enumerate(self.layers):
                attn = layer.self_attn
                h = layer.input_layernorm(x)
                q = attn.q_norm((attn.q_proj(h) + self._lora(hand, li, "q", h)).view(1, T, self.n_heads, self.d)).transpose(1, 2)[0]
                k = attn.k_norm(attn.k_proj(h).view(1, T, self.n_kv, self.d)).transpose(1, 2)[0]
                v = (attn.v_proj(h) + self._lora(hand, li, "v", h)).view(1, T, self.n_kv, self.d).transpose(1, 2)[0]
                self._append(hand, li, k, v)
                N = hand.K[li].shape[1]
                own_idx = torch.arange(N)
                keys = [self._rope(hand.K[li], own_idx + M * (own_idx >= t0))]
                vals = [hand.V[li]]
                masks = [own_idx[None, :] <= idx[:, None]]
                at = t0
                for p in peers:  # 2. attention sharing: what each peer has written
                    pk, pv = p.K[li][:, p.prompt_len:], p.V[li][:, p.prompt_len:]
                    m = pk.shape[1]
                    keys.append(self._rope(pk, at + torch.arange(m)))
                    vals.append(pv)
                    masks.append(reads.expand(T, m))
                    at += m
                for sdr in senders:  # 3. activation sharing: a routed sender's latest SLOTS positions at this layer
                    if sdr.K[li] is None or sdr.K[li].shape[1] == 0:
                        continue
                    n = min(SLOTS, sdr.K[li].shape[1])
                    keys.append(self._rope(sdr.K[li][:, -n:], t0 + M - n + torch.arange(n)))
                    vals.append(sdr.V[li][:, -n:])
                    masks.append(reads.expand(T, n))
                K_all, V_all = torch.cat(keys, dim=1), torch.cat(vals, dim=1)
                rep = self.n_heads // self.n_kv
                K_all, V_all = K_all.repeat_interleave(rep, dim=0), V_all.repeat_interleave(rep, dim=0)
                out = F.scaled_dot_product_attention(self._rope(q, q_pos)[None], K_all[None], V_all[None],
                                                     attn_mask=torch.cat(masks, dim=1)[None, None])
                out = out[0].transpose(0, 1).reshape(1, T, self.n_heads * self.d)
                x = x + attn.o_proj(out)
                x = x + layer.mlp(layer.post_attention_layernorm(x))
            hand.ids.extend(ids)
            return self.model.lm_head(self.lm.norm(x))[0, -1]

    @torch.no_grad()
    def forward_batch(self, hands: list, tokens: list) -> torch.Tensor:
        """One decode step for several hands in ONE pass: the projections and the MLP of every layer run
        once over all of them (this is where a step's cost is), while each hand's attention keeps its own
        layout exactly as in ``forward``. All hands step together, so each reads its peers as they stood
        at the start of the step. Returns the logits [B, vocab] (still on the device).

        Per step, not per layer: who reads whom, every position, and the rotary tables are worked out once and
        reused by all layers. A routed sender's slots are slices of its own cached keys and values (nothing is
        projected again for each receiver), attention uses grouped heads without copying keys, and a decode step
        needs no mask because every token a hand reads is one it may read."""
        with self.lock:
            B = len(hands)
            dev = self.lm.embed_tokens.weight.device
            plans, tables = [], []
            for hand in hands:
                n0, t0 = len(hand.ids), max(hand.prompt_len - 1, 0)
                peers = ([p for p in self.hands.values() if p is not hand and policy.can_attend(hand.ident, p.ident)]
                         if self.attention else [])
                peers = [(p, len(p.ids) - p.prompt_len) for p in peers if len(p.ids) > p.prompt_len]
                senders = ([p for p in self.hands.values() if p is not hand and policy.can_inject(p.ident, hand.ident)]
                           if self.activation else [])
                senders = [(p, min(SLOTS, len(p.ids))) for p in senders if len(p.ids) > 0]
                M = sum(m for _, m in peers)
                own = torch.arange(n0 + 1)
                pos = [own + M * (own >= t0)]
                at = t0
                for _, m in peers:
                    pos.append(at + torch.arange(m))
                    at += m
                for _, n in senders:
                    pos.append(t0 + M - n + torch.arange(n))
                pos.append(torch.tensor([n0 + M * int(n0 >= t0)]))  # the new token's own query position
                plans.append((n0, t0, peers, [(p, n, len(p.ids)) for p, n in senders], bool(n0 >= t0)))
                tables.append(torch.cat(pos).to(dev))
            x = self.lm.embed_tokens(torch.tensor([[t] for t in tokens], device=dev))  # [B,1,H]
            cs = []
            for pos in tables:  # one rotary table per hand per step, shared by every layer
                cos, sin = self.lm.rotary_emb(x, pos[None, :])
                cs.append((cos.to(x.dtype), sin.to(x.dtype)))
            for li, layer in enumerate(self.layers):
                attn = layer.self_attn
                h = layer.input_layernorm(x)
                q = attn.q_norm((attn.q_proj(h) + self._lora_rows(hands, li, "q", h)).view(B, 1, self.n_heads, self.d)).transpose(1, 2)
                k = attn.k_norm(attn.k_proj(h).view(B, 1, self.n_kv, self.d)).transpose(1, 2)
                v = (attn.v_proj(h) + self._lora_rows(hands, li, "v", h)).view(B, 1, self.n_kv, self.d).transpose(1, 2)
                outs = []
                for b, hand in enumerate(hands):
                    n0, t0, peers, senders, reads = plans[b]
                    cos, sin = cs[b]
                    self._append(hand, li, k[b], v[b])  # peers read start-of-step lengths, so storing now is safe
                    Kb, Vb = hand.K[li], hand.V[li]
                    if t0 and hand.kr[li] is None:  # the prompt's keys sit at fixed positions: rotate them once
                        hand.kr[li] = Kb[:, :t0] * cos[:, :t0] + _rotate_half(Kb[:, :t0]) * sin[:, :t0]
                    tk, tv = [Kb[:, t0:]], [Vb]
                    for p, m in peers:
                        tk.append(p.K[li][:, p.prompt_len:p.prompt_len + m])
                        tv.append(p.V[li][:, p.prompt_len:p.prompt_len + m])
                    for p, n, end in senders:  # slots: the sender's latest positions as they stood at step start
                        tk.append(p.K[li][:, end - n:end])
                        tv.append(p.V[li][:, end - n:end])
                    Kt = torch.cat(tk, dim=1) if len(tk) > 1 else tk[0]
                    V_all = torch.cat(tv, dim=1) if len(tv) > 1 else Vb
                    nk = t0 + Kt.shape[1]
                    Kt = Kt * cos[:, t0:nk] + _rotate_half(Kt) * sin[:, t0:nk]
                    K_all = torch.cat([hand.kr[li], Kt], dim=1) if t0 else Kt
                    qb = q[b] * cos[:, nk:] + _rotate_half(q[b]) * sin[:, nk:]
                    mask = None if reads else self._decode_mask(n0, t0, nk)
                    o = F.scaled_dot_product_attention(qb[None], K_all[None], V_all[None], attn_mask=mask, enable_gqa=True)
                    outs.append(o[0].transpose(0, 1).reshape(1, self.n_heads * self.d))
                x = x + attn.o_proj(torch.stack(outs))
                x = x + layer.mlp(layer.post_attention_layernorm(x))
            for hand, tk in zip(hands, tokens):
                hand.ids.append(tk)
            return self.model.lm_head(self.lm.norm(x))[:, 0]

    @staticmethod
    def _decode_mask(n0: int, t0: int, nk: int):
        """Only reached by a hand still before the first token that reads peers: it sees nothing beyond its own."""
        m = torch.zeros(1, nk, dtype=torch.bool)
        m[0, :n0 + 1] = True
        return m[None, None]

    PREFIX_CACHE, PREFIX_MIN = 8, 16

    def prefill_iter(self, hand: Hand, ids: list, *, prefix_len: int = 0, chunk: int = 24):
        """Read a role prompt (private). Its last token is run as an ordinary step, after the others,
        so that it - and so the first word the hand writes - already reads what peers have written.

        ``prefix_len``: the leading tokens every hand of this mind reads identically (the shared conversation).
        Those tokens never read peers, so their keys and values are the same for every hand with the same adapter:
        they are computed once and the other hands start from them (shared by reference, nothing copied); each
        hand then reads only its own role text. Long prompts are read in chunks, releasing the engine between
        chunks so the hands already writing are never held up for a whole prompt."""
        n = len(ids)
        if len(ids) == 1:
            hand.prompt_len = 1
            return self.forward(hand, ids[-1:])
        body = ids[:-1]
        start = 0
        shared = 0 < prefix_len <= len(body)
        if shared:
            with self.lock:
                akey = id(self.adapters.get((hand.ident.persona, hand.ident.lobe)))
                best, common = None, 0
                for entry in self._prefix:  # the longest stretch this hand's conversation shares with one already read
                    toks, ak = entry[0], entry[1]
                    if ak != akey:
                        continue
                    c = 0
                    for a_, b_ in zip(toks, ids[:prefix_len]):
                        if a_ != b_:
                            break
                        c += 1
                    if c > common:
                        best, common = entry, c
                if best is not None and common >= self.PREFIX_MIN:
                    hand.K, hand.V = [k[:, :common] for k in best[2]], [v[:, :common] for v in best[3]]
                    hand.ids, hand.prompt_len, start = list(ids[:common]), n, common
        if shared and start < prefix_len:
            while start < prefix_len and not hand.stop:
                end = min(start + chunk, prefix_len)
                self.forward(hand, body[start:end], prompt_len=n if start == 0 else None)
                start = end
                yield
            with self.lock:
                if not hand.stop:
                    ent = (tuple(ids[:prefix_len]), akey, list(hand.K), list(hand.V))
                    self._prefix = [e for e in self._prefix if e[0] != ent[0]] + [ent]
                    del self._prefix[:-self.PREFIX_CACHE]
        while start < len(body) and not hand.stop:
            self.forward(hand, body[start:start + chunk], prompt_len=n if start == 0 else None)
            start += chunk
            yield
        if not hand.ids:
            hand.prompt_len = n
        if hand.stop:
            return torch.zeros(self.model.config.vocab_size)
        return self.forward(hand, ids[-1:])

    async def run(self, fn, *args):
        """Run model compute where this engine keeps it, letting the other tasks of the loop go first."""
        import asyncio
        if self.compute is None:
            await asyncio.sleep(0)
            return fn(*args)
        return await asyncio.get_running_loop().run_in_executor(self.compute, fn, *args)

    async def step(self, hands: list, toks: list) -> list:
        """One token for each of these hands. Every flow of every mind that asks within the same moment is stepped
        in ONE batched pass, so a new conversation never waits behind another task's lanes, nor they behind it."""
        import asyncio
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        if not hasattr(self, "_asks"):
            self._asks, self._driver = [], None
        self._asks.append((hands, toks, fut))
        if self._driver is None or self._driver.done():
            self._driver = asyncio.ensure_future(self._drive())
        return await fut

    async def _drive(self) -> None:
        import asyncio
        while self._asks:
            await asyncio.sleep(0)            # let every flow that is ready to step put its hands in
            asks, self._asks = self._asks, []
            hands = [h for a in asks for h in a[0]]
            toks = [t for a in asks for t in a[1]]
            try:
                nxt = await self.run(lambda: self.forward_batch(hands, toks).argmax(-1).tolist())
            except BaseException as e:  # noqa: BLE001 -- every waiting flow hears of it
                for _, _, fut in asks:
                    if not fut.done():
                        fut.set_exception(e)
                continue
            i = 0
            for hs, _, fut in asks:
                if not fut.done():
                    fut.set_result(nxt[i:i + len(hs)])
                i += len(hs)

    def prefill(self, hand: Hand, ids: list, *, prefix_len: int = 0, chunk: int = 24) -> torch.Tensor:
        """``prefill_iter`` run to the end by the caller's own thread (tests, tools)."""
        it = self.prefill_iter(hand, ids, prefix_len=prefix_len, chunk=chunk)
        while True:
            try:
                next(it)
            except StopIteration as done:
                return done.value
