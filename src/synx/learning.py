"""Learning from scored splitting decisions (Adaptive Concurrency manual; main manual ch. 12).

* LoRA, never a blind change of the base weights: the frozen baseline stays in memory and on disk, and
  removing the adapter gives back the stock model exactly.
* Training data is what store.py kept: each big R's decision text with its reward. Positive rewards are
  pulled up, negative ones pushed down (unlikelihood), weighted by size of reward.
* Promotion is gated on held-out evidence: the rewarded behaviour must become more likely on prompts the
  adapter never saw, and ordinary capability must not degrade. A failing adapter is kept as a rejected
  version and the current one stays. Versions are directories; `current` is switched with an atomic rename;
  rollback restores the previous known-good version (or the baseline).
"""
from __future__ import annotations

import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base, self.rank, self.scale, self.enabled = base, rank, alpha / rank, True
        self.A = nn.Parameter(torch.randn(rank, base.in_features, dtype=base.weight.dtype) / rank ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype))

    def forward(self, x):
        y = self.base(x)
        return y + self.scale * ((x @ self.A.T) @ self.B.T) if self.enabled else y


TARGETS = ("q_proj", "v_proj")


def attach(model, rank: int = 4, alpha: float = 8.0) -> list[nn.Parameter]:
    """Wrap the attention projections of every layer; base weights stay frozen."""
    params = []
    for layer in model.model.layers:
        for name in TARGETS:
            cur = getattr(layer.self_attn, name)
            if not isinstance(cur, LoRALinear):
                cur = LoRALinear(cur, rank, alpha)
                setattr(layer.self_attn, name, cur)
            params += [cur.A, cur.B]
    return params


def loras(model):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def set_enabled(model, on: bool) -> None:
    for m in loras(model):
        m.enabled = on


def detach(model) -> None:
    for layer in model.model.layers:
        for name in TARGETS:
            cur = getattr(layer.self_attn, name)
            if isinstance(cur, LoRALinear):
                setattr(layer.self_attn, name, cur.base)


def state(model) -> dict:
    return {f"{i}": (m.A.detach().clone(), m.B.detach().clone()) for i, m in enumerate(loras(model))}


def load_state(model, st: dict, rank: int, alpha: float) -> None:
    attach(model, rank, alpha)
    for i, m in enumerate(loras(model)):
        a, b = st[f"{i}"]
        m.A.data.copy_(a)
        m.B.data.copy_(b)


def _logp(model, tok, prompt: str, completion: str) -> torch.Tensor:
    """Mean log-probability of the completion's tokens given the prompt."""
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(completion, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p + c])
    logits = model(input_ids=ids).logits[0, len(p) - 1:-1]
    return F.log_softmax(logits.float(), -1).gather(1, torch.tensor(c)[:, None]).mean()


REWARD_SCALE = 40.0  # the size of a full reward (scoring.ILLUSTRATIVE correct); a small reward is a small step


def train(model, tok, examples: list[dict], *, steps: int = 20, lr: float = 1e-3, rank: int = 4,
          alpha: float = 8.0) -> dict:
    """Reward-weighted update of the LoRA parameters only."""
    params = attach(model, rank, alpha)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    top = max(REWARD_SCALE, max(abs(e["reward"]) for e in examples))
    losses = []
    with torch.enable_grad():
        for _ in range(steps):
            total = 0.0
            for e in examples:
                w = e["reward"] / top
                lp = _logp(model, tok, e["prompt"], e["completion"])
                # good behaviour: raise its log-prob; bad behaviour: lower it, never below a floor (no collapse)
                loss = -w * lp if w > 0 else (-w) * torch.clamp(lp, min=-6.0)
                (loss / len(examples)).backward()
                total += float(loss)
            opt.step()
            opt.zero_grad()
            losses.append(total / len(examples))
    for p in params:
        p.requires_grad_(False)
    return {"losses": losses, "rank": rank, "alpha": alpha}


@torch.no_grad()
def evaluate(model, tok, good: list[dict], bad: list[dict], general: list[str]) -> dict:
    """Held-out numbers: how likely the rewarded decisions are, how likely the punished ones are, and how well
    the model still reads ordinary text."""
    m = lambda xs: float(torch.stack([_logp(model, tok, e["prompt"], e["completion"]) for e in xs]).mean()) if xs else 0.0
    g = float(torch.stack([_logp(model, tok, "Text:\n", t) for t in general]).mean()) if general else 0.0
    return {"good": m(good), "bad": m(bad), "general": g}


class Registry:
    """Versioned adapters for one persona. The baseline is 'no adapter' and always remains."""

    def __init__(self, root: str, persona: str) -> None:
        if not persona:
            raise ValueError("an adapter belongs to a persona")
        self.dir = os.path.join(root, persona)
        os.makedirs(self.dir, exist_ok=True)

    def _read(self, name: str):
        p = os.path.join(self.dir, name)
        return json.load(open(p)) if os.path.exists(p) else None

    def _write_atomic(self, name: str, data) -> None:
        tmp = os.path.join(self.dir, name + ".tmp")
        json.dump(data, open(tmp, "w"))
        os.replace(tmp, os.path.join(self.dir, name))  # the version boundary is one rename

    def history(self) -> list[str]:
        return (self._read("history.json") or [])

    @property
    def current(self) -> str | None:
        return (self._read("current.json") or {}).get("version")

    def save(self, model, meta: dict, status: str) -> str:
        n = len([d for d in os.listdir(self.dir) if d.startswith("v")]) + 1
        v = f"v{n:04d}"
        os.makedirs(os.path.join(self.dir, v))
        torch.save(state(model), os.path.join(self.dir, v, "adapter.pt"))
        json.dump({**meta, "status": status, "ts": time.time()}, open(os.path.join(self.dir, v, "meta.json"), "w"))
        return v

    def promote(self, version: str) -> None:
        self._write_atomic("history.json", self.history() + [self.current] if self.current else self.history())
        self._write_atomic("current.json", {"version": version})

    def rollback(self) -> str | None:
        hist = self.history()
        prev = hist.pop() if hist else None
        self._write_atomic("history.json", hist)
        self._write_atomic("current.json", {"version": prev})
        return prev

    def apply(self, model) -> str | None:
        """Make the model match the registry's current version (or the stock baseline)."""
        detach(model)
        v = self.current
        if v:
            meta = json.load(open(os.path.join(self.dir, v, "meta.json")))
            st = torch.load(os.path.join(self.dir, v, "adapter.pt"), weights_only=True)
            load_state(model, st, meta["rank"], meta["alpha"])
        return v


def train_and_gate(model, tok, reg: Registry, examples: list[dict], *, held_good: list[dict], held_bad: list[dict],
                   general: list[str], steps: int = 20, lr: float = 1e-3, margin: float = 0.05,
                   general_tolerance: float = 0.05) -> dict:
    """Train on `examples`, judge on held-out data, promote only with evidence; otherwise keep the old version."""
    reg.apply(model)  # start from the current known-good state
    before = evaluate(model, tok, held_good, held_bad, general)
    detach(model)
    info = train(model, tok, examples, steps=steps, lr=lr)
    after = evaluate(model, tok, held_good, held_bad, general)
    gap_before, gap_after = before["good"] - before["bad"], after["good"] - after["bad"]
    ok_behaviour = gap_after - gap_before >= margin           # rewarded decisions more likely than punished ones
    ok_general = after["general"] >= before["general"] - general_tolerance * abs(before["general"])
    meta = {"rank": info["rank"], "alpha": info["alpha"], "before": before, "after": after,
            "examples": len(examples), "ok_behaviour": ok_behaviour, "ok_general": ok_general}
    promoted = ok_behaviour and ok_general
    v = reg.save(model, meta, "promoted" if promoted else "rejected")
    if promoted:
        reg.promote(v)
    reg.apply(model)  # the model now equals the registry: new version, or the previous known-good one
    return {"version": v, "promoted": promoted, **meta, "losses": info["losses"]}


GENERAL_TEXT = ["The river bends twice before it reaches the sea, and the town sits on the second bend.",
                "To boil an egg, lower it into hot water and wait about nine minutes."]


class Learner:
    """Per-turn learning with the gate (manual ch. 12 and the Adaptive Concurrency manual).

    After every turn, the turn's scored splitting decision updates the persona's LoRA adapter in a few tiny
    steps; the update goes live only if the gate passes, otherwise the previous known-good weights keep
    serving and the rejected version is kept for audit. Training runs on a shadow copy of the model so the
    weights serving live turns never change mid-step; a promotion is copied into the live model in one
    locked swap (the atomic version boundary). On the real 32B the shadow is the separate training worker.
    """

    def __init__(self, model, tok, root: str, *, engine=None, steps: int = 2, lr: float = 5e-5,
                 general_tolerance: float = 0.05, own_margin: float = 0.0, probes: int = 6, shadow=None) -> None:
        import copy
        self.live, self.tok, self.root, self.engine = model, tok, root, engine
        # the shadow shares the model's (frozen) base tensors, so it costs no second copy of the weights; only its
        # adapter modules are its own, and training never touches what serves live turns
        memo = {id(t): t for t in list(model.parameters()) + list(model.buffers())}
        self.shadow = shadow if shadow is not None else copy.deepcopy(model, memo)
        self.steps, self.lr, self.tol, self.own_margin, self.nprobes = steps, lr, general_tolerance, own_margin, probes
        self.log: list[dict] = []

    def _swap_live(self, reg: Registry) -> None:
        import contextlib
        lock = self.engine.lock if self.engine is not None else contextlib.nullcontext()
        with lock:  # one locked swap: serving sees the old version or the new one, never a mixture
            reg.apply(self.live)

    def after_turn(self, persona: str, store) -> dict | None:
        new = [e for e in store.examples(persona, "R", only_unused=True) if e["reward"] != 0]
        if not new:
            return None
        old = [e for e in store.examples(persona, "R") if e["used_in"] and e["reward"] != 0][-self.nprobes:]
        reg = Registry(self.root, persona)
        reg.apply(self.shadow)                       # start from what serves now
        m, tok = self.shadow, self.tok
        good = [e for e in old if e["reward"] > 0]
        bad = [e for e in old if e["reward"] < 0]
        before = evaluate(m, tok, good, bad, GENERAL_TEXT)
        own_before = {e["id"]: float(_no_grad_logp(m, tok, e)) for e in new}
        base_state = state(m) if loras(m) else None
        info = train(m, tok, new, steps=self.steps, lr=self.lr)
        after = evaluate(m, tok, good, bad, GENERAL_TEXT)
        own_ok = all((float(_no_grad_logp(m, tok, e)) - own_before[e["id"]]) * (1 if e["reward"] > 0 else -1)
                     > self.own_margin for e in new)  # the turn's own lesson moved the right way
        gap_ok = (not (good and bad)) or (after["good"] - after["bad"]) >= (before["good"] - before["bad"]) - 0.05
        gen_ok = after["general"] >= before["general"] - self.tol * abs(before["general"])
        promoted = own_ok and gap_ok and gen_ok
        meta = {"rank": info["rank"], "alpha": info["alpha"], "before": before, "after": after, "turn_examples": len(new),
                "own_ok": own_ok, "gap_ok": gap_ok, "general_ok": gen_ok}
        v = reg.save(m, meta, "promoted" if promoted else "rejected")
        if promoted:
            reg.promote(v)
        store.mark_used(persona, [e["id"] for e in new], v)
        reg.apply(m)                                  # shadow follows the registry again
        if promoted:
            self._swap_live(reg)
        out = {"persona": persona, "version": v, "promoted": promoted,
               **{k: meta[k] for k in ("own_ok", "gap_ok", "general_ok", "before", "after")}}
        self.log.append(out)
        return out


@torch.no_grad()
def _no_grad_logp(model, tok, e) -> torch.Tensor:
    return _logp(model, tok, e["prompt"], e["completion"])
