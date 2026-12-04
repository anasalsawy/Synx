"""Can a custom forward (the kind Synx's engine is) run inside an NDIF job, and does a registered module run there?"""
import json, os, time, traceback

import torch
import nnsight
from nnsight import CONFIG, LanguageModel

CONFIG.set_default_api_key(os.environ["NDIF_API_KEY"])
try:
    CONFIG.APP.REMOTE_LOGGING = False
except Exception:
    pass
NAME = os.environ.get("NDIF_MODEL") or os.environ["NDIF_MODELS"].split(",")[0].strip()
RESULTS = []


def report(check_name, ok, **kw):
    line = json.dumps({"check": check_name, "ok": ok, **kw}, default=str)
    RESULTS.append(line)
    print("RESULT " + line, flush=True)


def check(name):
    def wrap(fn):
        t0 = time.perf_counter()
        try:
            report(name, True, secs=None, **(fn() or {}))
            RESULTS[-1] = RESULTS[-1].replace('"secs": null', f'"secs": {round(time.perf_counter() - t0, 2)}')
        except Exception as e:
            report(name, False, secs=round(time.perf_counter() - t0, 2), error=f"{type(e).__name__}: {str(e)[:500]}",
                   tb=traceback.format_exc()[-700:])
        return fn
    return wrap


model = LanguageModel(NAME)
lm = model.model
layers = lm.layers
N = len(layers)
cfg = model._model.config if hasattr(model, "_model") else model.config
report("config", True, layers=N, heads=cfg.num_attention_heads, kv=cfg.num_key_value_heads,
       head_dim=getattr(cfg, "head_dim", None), hidden=cfg.hidden_size,
       attn_has_qk_norm=None, layer_types=str(getattr(cfg, "layer_types", None))[:200],
       model_type=cfg.model_type)


@check("direct_module_calls_inside_trace")
def _():
    with model.trace("The sea is", remote=True):
        x = lm.embed_tokens(torch.tensor([[1, 2, 3]], device=model.device if hasattr(model, "device") else "cuda"))
        h = layers[0].input_layernorm(x)
        q = layers[0].self_attn.q_proj(h)
        out = q.shape.save() if hasattr(q.shape, "save") else None
        qs = q.sum().save()
    return {"q_sum_finite": bool(torch.isfinite(qs).item())}


@check("manual_forward_over_all_layers_matches_normal_forward")
def _():
    ids = [1, 4, 9, 16, 25, 36]
    with model.trace(ids, remote=True):
        ref = model.lm_head.output[0, -1].argmax(-1).save()
    with model.trace(["x"], remote=True):          # a throwaway trace so the manual loop runs in its own job below
        pass
    t0 = time.perf_counter()
    with model.trace(ids, remote=True):
        x = lm.embed_tokens(torch.tensor([ids], device="cuda"))
        pos = torch.arange(len(ids), device="cuda")[None, :]
        cos, sin = lm.rotary_emb(x, pos)
        mine = None
        for li in range(N):
            layer = layers[li]
            h = layer.input_layernorm(x)
            o = layer.self_attn(hidden_states=h, position_embeddings=(cos, sin), attention_mask=None)
            a = o[0] if isinstance(o, tuple) else o
            x = x + a
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        mine = model.lm_head(lm.norm(x))[0, -1].argmax(-1).save()
    return {"ref_token": int(ref), "manual_token": int(mine), "match": int(ref) == int(mine),
            "manual_secs": round(time.perf_counter() - t0, 2)}


@check("registered_module_runs_remotely")
def _():
    import types, sys
    mod = types.ModuleType("probe_mod")
    src = "import torch\ndef f(x):\n    return (x * 2).sum()\n"
    exec(src, mod.__dict__)
    sys.modules["probe_mod"] = mod
    nnsight.register("probe_mod")
    import probe_mod
    with model.trace("The sea is", remote=True):
        x = lm.embed_tokens(torch.tensor([[1, 2, 3]], device="cuda"))
        v = probe_mod.f(x).save()
    return {"value_finite": bool(torch.isfinite(v).item())}


@check("python_state_persists_across_traces_in_a_session")
def _():
    with model.session(remote=True):
        state = {"k": []}
        for step in range(3):
            with model.trace("The sea is"):
                h = layers[10].output
                h = h[0] if isinstance(h, tuple) else h
                state["k"].append(h[0, -1].clone())
        n = len(state["k"])
        cnt = torch.tensor(n).save()
    return {"entries_kept": int(cnt)}


print("SUMMARY_BEGIN")
for _l in RESULTS:
    print("RESULT " + _l, flush=True)
print("SUMMARY_END", flush=True)
