"""The shared mind's compute: several hands (lanes) run one model together and share two ways.

Written for Qwen3 decoder models, from the model's own layers. Each hand keeps its own keys and
values per layer and its own token positions. At every layer, a hand's attention reads

  1. its own keys and values (causal, as the model normally does),
  2. attention sharing: the keys and values of every token that every other hand of the same persona
     has *written* (role prompts stay private), placed in the positions just before the reader's
     new tokens, as context that came before them;
  3. activation sharing: for every hand whose route into this one exists (policy.can_inject), that
     hand's most recent SLOTS layer-input states at this layer, written as reserved positions in front
     of the reader's new tokens (the original Sync design: the sender's states are written into the
     receiver's slot positions at every layer; the receiver's own tokens are never changed). Full
     strength: there is no gate, scale or mixing weight, and nothing is ever blended into a hand's
     own hidden states. A hand with no route into it gets no slots.

Nobody waits for anybody: a hand reads whatever its peers have computed so far.
"""
from __future__ import annotations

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
    K: list = field(default_factory=list)          # per layer [n_kv, N, d], unrotated
    V: list = field(default_factory=list)
    states: list = field(default_factory=list)     # per layer [<=SLOTS, H]: latest layer-input states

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
        self.lock = threading.RLock()

    # ---- hands --------------------------------------------------------------------------------
    def add_hand(self, name: str, ident: policy.Ident) -> Hand:
        with self.lock:
            if name in self.hands:
                raise ValueError(f"hand {name!r} exists")
            n = len(self.layers)
            h = Hand(name, ident, K=[None] * n, V=[None] * n, states=[None] * n)
            self.hands[name] = h
            return h

    def remove_hand(self, name: str) -> None:
        with self.lock:
            self.hands.pop(name, None)

    def peer_positions(self, hand: Hand, peer: Hand, pos0: int, m: int) -> torch.Tensor:
        """Where a peer's m written tokens sit for ``hand``: just before its new tokens."""
        return pos0 - m + torch.arange(m)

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
                incoming = x[0]  # this layer's input states for the new tokens
                h = layer.input_layernorm(x)
                q = attn.q_norm((attn.q_proj(h) + self._lora(hand, li, "q", h)).view(1, T, self.n_heads, self.d)).transpose(1, 2)[0]
                k = attn.k_norm(attn.k_proj(h).view(1, T, self.n_kv, self.d)).transpose(1, 2)[0]
                v = (attn.v_proj(h) + self._lora(hand, li, "v", h)).view(1, T, self.n_kv, self.d).transpose(1, 2)[0]
                hand.K[li] = k if hand.K[li] is None else torch.cat([hand.K[li], k], dim=1)
                hand.V[li] = v if hand.V[li] is None else torch.cat([hand.V[li], v], dim=1)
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
                for sdr in senders:  # 3. activation sharing: a routed sender's latest states as slots
                    st = sdr.states[li]
                    if st is None or st.shape[0] == 0:
                        continue
                    n = st.shape[0]
                    sx = layer.input_layernorm(st[None])
                    sk = attn.k_norm(attn.k_proj(sx).view(1, n, self.n_kv, self.d)).transpose(1, 2)[0]
                    sv = attn.v_proj(sx).view(1, n, self.n_kv, self.d).transpose(1, 2)[0]
                    keys.append(self._rope(sk, t0 + M - n + torch.arange(n)))
                    vals.append(sv)
                    masks.append(reads.expand(T, n))
                K_all, V_all = torch.cat(keys, dim=1), torch.cat(vals, dim=1)
                rep = self.n_heads // self.n_kv
                K_all, V_all = K_all.repeat_interleave(rep, dim=0), V_all.repeat_interleave(rep, dim=0)
                out = F.scaled_dot_product_attention(self._rope(q, q_pos)[None], K_all[None], V_all[None],
                                                     attn_mask=torch.cat(masks, dim=1)[None, None])
                out = out[0].transpose(0, 1).reshape(1, T, self.n_heads * self.d)
                x = x + attn.o_proj(out)
                x = x + layer.mlp(layer.post_attention_layernorm(x))
                keep = incoming if hand.states[li] is None else torch.cat([hand.states[li], incoming], dim=0)
                hand.states[li] = keep[-SLOTS:].detach().clone()
            hand.ids.extend(ids)
            return self.model.lm_head(self.lm.norm(x))[0, -1]

    @torch.no_grad()
    def forward_batch(self, hands: list, tokens: list) -> list:
        """One decode step for several hands in ONE pass: the projections and the MLP of every layer run
        once over all of them (this is where a step's cost is), while each hand's attention keeps its own
        layout exactly as in ``forward``. All hands step together, so each reads its peers as they stood
        at the start of the step. Returns one logits vector per hand."""
        with self.lock:
            B = len(hands)
            plans = []
            for hand, tk in zip(hands, tokens):
                n0, t0 = len(hand.ids), max(hand.prompt_len - 1, 0)
                peers = ([p for p in self.hands.values() if p is not hand and policy.can_attend(hand.ident, p.ident)]
                         if self.attention else [])
                peers = [(p, len(p.ids) - p.prompt_len) for p in peers if len(p.ids) > p.prompt_len]
                senders = ([p for p in self.hands.values() if p is not hand and policy.can_inject(p.ident, hand.ident)]
                           if self.activation else [])
                snap = [list(p.states) for p in senders]  # states as they stand at the start of the step
                plans.append((n0, t0, peers, senders, snap, sum(m for _, m in peers)))
            x = self.lm.embed_tokens(torch.tensor([[t] for t in tokens]))  # [B,1,H]
            rep = self.n_heads // self.n_kv
            for li, layer in enumerate(self.layers):
                attn = layer.self_attn
                incoming = x[:, 0]
                h = layer.input_layernorm(x)
                q = attn.q_norm((attn.q_proj(h) + self._lora_rows(hands, li, "q", h)).view(B, 1, self.n_heads, self.d)).transpose(1, 2)
                k = attn.k_norm(attn.k_proj(h).view(B, 1, self.n_kv, self.d)).transpose(1, 2)
                v = (attn.v_proj(h) + self._lora_rows(hands, li, "v", h)).view(B, 1, self.n_kv, self.d).transpose(1, 2)
                outs = []
                for b, hand in enumerate(hands):
                    n0, t0, peers, senders, snap, M = plans[b]
                    Kb = k[b] if hand.K[li] is None else torch.cat([hand.K[li], k[b]], dim=1)
                    Vb = v[b] if hand.V[li] is None else torch.cat([hand.V[li], v[b]], dim=1)
                    N = Kb.shape[1]
                    own_idx = torch.arange(N)
                    keys = [self._rope(Kb, own_idx + M * (own_idx >= t0))]
                    vals = [Vb]
                    reads = bool(n0 >= t0)
                    masks = [(own_idx <= n0)[None, :]]
                    at = t0
                    for p, m in peers:
                        pk, pv = p.K[li][:, p.prompt_len:p.prompt_len + m], p.V[li][:, p.prompt_len:p.prompt_len + m]
                        keys.append(self._rope(pk, at + torch.arange(m)))
                        vals.append(pv)
                        masks.append(torch.full((1, m), reads))
                        at += m
                    for si, sdr in enumerate(senders):
                        st = snap[si][li]
                        if st is None or st.shape[0] == 0:
                            continue
                        n = st.shape[0]
                        sx = layer.input_layernorm(st[None])
                        sk = attn.k_norm(attn.k_proj(sx).view(1, n, self.n_kv, self.d)).transpose(1, 2)[0]
                        sv = attn.v_proj(sx).view(1, n, self.n_kv, self.d).transpose(1, 2)[0]
                        keys.append(self._rope(sk, t0 + M - n + torch.arange(n)))
                        vals.append(sv)
                        masks.append(torch.full((1, n), reads))
                    K_all = torch.cat(keys, dim=1).repeat_interleave(rep, dim=0)
                    V_all = torch.cat(vals, dim=1).repeat_interleave(rep, dim=0)
                    qb = self._rope(q[b], torch.tensor([n0 + M * int(n0 >= t0)]))
                    o = F.scaled_dot_product_attention(qb[None], K_all[None], V_all[None],
                                                       attn_mask=torch.cat(masks, dim=1)[None, None])
                    outs.append(o[0].transpose(0, 1).reshape(1, self.n_heads * self.d))
                    hand.K[li], hand.V[li] = Kb, Vb  # peers read start-of-step lengths, so storing now is safe
                x = x + attn.o_proj(torch.stack(outs))
                x = x + layer.mlp(layer.post_attention_layernorm(x))
                for b, hand in enumerate(hands):
                    keep = incoming[b:b + 1] if hand.states[li] is None else torch.cat([hand.states[li], incoming[b:b + 1]], 0)
                    hand.states[li] = keep[-SLOTS:].detach().clone()
            for hand, tk in zip(hands, tokens):
                hand.ids.append(tk)
            logits = self.model.lm_head(self.lm.norm(x))[:, 0]
            return [logits[b] for b in range(B)]

    def prefill(self, hand: Hand, ids: list) -> torch.Tensor:
        """Read a role prompt (private). Its last token is run as an ordinary step, after the others,
        so that it - and so the first word the hand writes - already reads what peers have written."""
        self.forward(hand, ids[:-1], prompt_len=len(ids)) if len(ids) > 1 else None
        if len(ids) == 1:
            hand.prompt_len = 1
        return self.forward(hand, ids[-1:])
