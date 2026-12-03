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
          alpha: float = 8.0, baseline: float = 0.0, opt_state: dict | None = None) -> dict:
    """Policy-learning update of the LoRA parameters only: loss = -advantage x log p(selected decision), where the
    advantage is the reward relative to ``baseline`` (the role's recent average). Never adds a score to a weight.
    ``opt_state`` resumes the optimizer from the last accepted checkpoint."""
    params = attach(model, rank, alpha)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    if opt_state is not None:
        opt.load_state_dict(opt_state)
    top = max(REWARD_SCALE, max(abs(e["reward"] - baseline) for e in examples))
    first_grad = None
    losses = []
    with torch.enable_grad():
        for _ in range(steps):
            total = 0.0
            for e in examples:
                w = (e["reward"] - baseline) / top  # the advantage
                lp = _logp(model, tok, e["prompt"], e["completion"])
                # good behaviour: raise its log-prob; bad behaviour: lower it, never below a floor (no collapse)
                loss = -w * lp if w > 0 else (-w) * torch.clamp(lp, min=-6.0)
                (loss / len(examples)).backward()
                total += float(loss)
            if first_grad is None:
                first_grad = [float(p.grad.norm()) if p.grad is not None else 0.0 for p in params]
            opt.step()
            opt.zero_grad()
            losses.append(total / len(examples))
    for p in params:
        p.requires_grad_(False)
    steps_done = opt.state_dict()["state"]
    step = int(next(iter(steps_done.values()))["step"]) if steps_done else 0
    return {"losses": losses, "rank": rank, "alpha": alpha, "opt_state": opt.state_dict(), "step": step,
            "grad_norms": first_grad}


@torch.no_grad()
def evaluate(model, tok, good: list[dict], bad: list[dict], general: list[str]) -> dict:
    """Held-out numbers: how likely the rewarded decisions are, how likely the punished ones are, and how well
    the model still reads ordinary text."""
    m = lambda xs: float(torch.stack([_logp(model, tok, e["prompt"], e["completion"]) for e in xs]).mean()) if xs else 0.0
    g = float(torch.stack([_logp(model, tok, "Text:\n", t) for t in general]).mean()) if general else 0.0
    return {"good": m(good), "bad": m(bad), "general": g}


class Registry:
    """Versioned adapters for one persona. The baseline is 'no adapter' and always remains."""

    def __init__(self, root: str, persona: str, role: str | None = None) -> None:
        if not persona:
            raise ValueError("an adapter belongs to a persona")
        # one lineage per (persona, role): a lesson for R never touches L's, B's or r's weights
        self.dir = os.path.join(root, persona, role) if role else os.path.join(root, persona)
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

    @staticmethod
    def _sha(path: str) -> str:
        import hashlib
        return hashlib.sha256(open(path, "rb").read()).hexdigest()

    def save(self, model, meta: dict, status: str, opt_state: dict | None = None) -> str:
        """A durable checkpoint: adapter weights, optimizer state, training step and an integrity hash."""
        n = len([d for d in os.listdir(self.dir) if d.startswith("v")]) + 1
        v = f"v{n:04d}"
        os.makedirs(os.path.join(self.dir, v))
        ap = os.path.join(self.dir, v, "adapter.pt")
        torch.save(state(model), ap)
        if opt_state is not None:
            torch.save(opt_state, os.path.join(self.dir, v, "optimizer.pt"))
        step = int(meta.get("step", 0))
        json.dump({**meta, "status": status, "ts": time.time(), "sha256": self._sha(ap), "step": step,
                   "has_optimizer": opt_state is not None}, open(os.path.join(self.dir, v, "meta.json"), "w"))
        return v

    def meta(self, version: str) -> dict:
        return json.load(open(os.path.join(self.dir, version, "meta.json")))

    def load_adapter(self, version: str | None = None):
        """(state, meta) of a version, integrity-checked, or (None, None) for the baseline."""
        version = version or self.current
        if not version:
            return None, None
        meta = self.meta(version)
        ap = os.path.join(self.dir, version, "adapter.pt")
        if meta.get("sha256") and self._sha(ap) != meta["sha256"]:
            raise RuntimeError(f"checkpoint {version} failed its integrity check")
        return torch.load(ap, weights_only=True), meta

    def load_optimizer(self, version: str | None = None):
        version = version or self.current
        p = os.path.join(self.dir, version, "optimizer.pt") if version else None
        return torch.load(p, weights_only=True) if p and os.path.exists(p) else None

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
            st, meta = self.load_adapter(v)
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
    """Per-turn learning with the gate, for every lobe (manual ch. 12; Adaptive Concurrency; Learning spec).

    After every turn each scored lobe (L, B, R, r) has its own lesson. A lesson trains that role's own LoRA lineage
    in a few tiny steps (policy loss on the advantage), on a shadow copy that shares the frozen base tensors; the
    result goes live only through the gate (own lesson moved the right way, held-out good-vs-bad gap not worse,
    general text within tolerance). A promotion is installed for that persona's role only, in one locked swap.
    Each accepted checkpoint keeps weights, optimizer state, step and an integrity hash, so training resumes from
    the last accepted state (``restore``) after a restart.
    """

    ROLES = ("L", "B", "R", "r")

    def __init__(self, model, tok, root: str, *, engine, steps: int = 2, lr: float = 5e-5,
                 general_tolerance: float = 0.05, own_margin: float = 0.0, probes: int = 6, shadow=None) -> None:
        import copy
        if engine is None:
            raise ValueError("learning installs per-role adapters in the engine")
        self.live, self.tok, self.root, self.engine = model, tok, root, engine
        memo = {id(t): t for t in list(model.parameters()) + list(model.buffers())}
        self.shadow = shadow if shadow is not None else copy.deepcopy(model, memo)
        self.steps, self.lr, self.tol, self.own_margin, self.nprobes = steps, lr, general_tolerance, own_margin, probes
        self.log: list[dict] = []

    def restore(self, persona: str) -> list[str]:
        """Install each role's last accepted adapter for this persona (after a restart or scale-to-zero)."""
        out = []
        for role in self.ROLES:
            st, meta = Registry(self.root, persona, role).load_adapter()
            if st is not None:
                self.engine.set_adapter(persona, role, st, meta)
                out.append(role)
        return out

    def after_turn(self, persona: str, store, idle=None) -> dict | None:
        """Learn from this persona's unused lessons, one role at a time. ``idle()`` is asked between roles: when a
        turn is being served the rest waits (its lessons stay unused for the next round), so learning never
        competes with a person waiting for an answer."""
        roles = [r for r in self.ROLES if r in store.roles_with_lessons(persona)]
        if not roles:
            return None
        res = {}
        for role in roles:
            if idle is not None and not idle():
                break
            res[role] = self._learn_role(persona, role, store)
        return {"persona": persona, "roles": res}

    def _learn_role(self, persona: str, role: str, store) -> dict:
        new = [e for e in store.examples(persona, role, only_unused=True) if e["reward"] != 0]
        old = [e for e in store.examples(persona, role) if e["used_in"] and e["reward"] != 0][-self.nprobes:]
        reg = Registry(self.root, persona, role)
        reg.apply(self.shadow)                       # start from what serves this role now
        m, tok = self.shadow, self.tok
        baseline = sum(e["reward"] for e in old) / len(old) if old else 0.0
        good = [e for e in old if e["reward"] > 0]
        bad = [e for e in old if e["reward"] < 0]
        before = evaluate(m, tok, good, bad, GENERAL_TEXT)
        own_before = {e["id"]: float(_no_grad_logp(m, tok, e)) for e in new}
        opt_state, prev = reg.load_optimizer(), reg.current
        step0 = reg.meta(prev).get("step", 0) if prev else 0
        info = train(m, tok, new, steps=self.steps, lr=self.lr, baseline=baseline, opt_state=opt_state)
        after = evaluate(m, tok, good, bad, GENERAL_TEXT)
        sign = lambda e: 1 if e["reward"] - baseline > 0 else -1
        own_ok = all((float(_no_grad_logp(m, tok, e)) - own_before[e["id"]]) * sign(e) > self.own_margin for e in new)
        gap_ok = (not (good and bad)) or (after["good"] - after["bad"]) >= (before["good"] - before["bad"]) - 0.05
        gen_ok = after["general"] >= before["general"] - self.tol * abs(before["general"])
        promoted = own_ok and gap_ok and gen_ok
        meta = {"role": role, "rank": info["rank"], "alpha": info["alpha"], "before": before, "after": after,
                "turn_examples": len(new), "own_ok": own_ok, "gap_ok": gap_ok, "general_ok": gen_ok,
                "baseline": baseline, "step": step0 + info["step"], "grad_norms": info["grad_norms"]}
        v = reg.save(m, meta, "promoted" if promoted else "rejected", opt_state=info["opt_state"])
        if promoted:
            reg.promote(v)
        store.mark_used(persona, [e["id"] for e in new], v)
        reg.apply(m)                                  # shadow follows the registry again
        if promoted:
            st, mt = reg.load_adapter()
            self.engine.set_adapter(persona, role, st, mt)   # this persona's role only, one locked swap
        out = {"persona": persona, "role": role, "version": v, "promoted": promoted,
               **{k: meta[k] for k in ("own_ok", "gap_ok", "general_ok", "before", "after", "step")}}
        self.log.append(out)
        return out


@torch.no_grad()
def _no_grad_logp(model, tok, e) -> torch.Tensor:
    return _logp(model, tok, e["prompt"], e["completion"])
