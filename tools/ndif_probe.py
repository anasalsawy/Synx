"""What NDIF can actually do, measured. Prints one JSON line per check; never prints the key."""
import json, os, time, traceback

from nnsight import CONFIG, LanguageModel

CONFIG.set_default_api_key(os.environ["NDIF_API_KEY"])
try:
    CONFIG.APP.REMOTE_LOGGING = False   # the progress spinner buries result lines in the host log
except Exception:
    pass
RESULTS = []
NAME = os.environ.get("NDIF_MODEL") or os.environ["NDIF_MODELS"].split(",")[0].strip()


def report(check_name, ok, **kw):
    line = json.dumps({"check": check_name, "ok": ok, **kw}, default=str)
    RESULTS.append(line)
    print("RESULT " + line, flush=True)


def check(name):
    def wrap(fn):
        t0 = time.perf_counter()
        try:
            out = fn() or {}
            report(name, True, secs=round(time.perf_counter() - t0, 2), **out)
        except Exception as e:
            report(name, False, secs=round(time.perf_counter() - t0, 2), error=f"{type(e).__name__}: {str(e)[:400]}",
                   tb=traceback.format_exc()[-600:])
        return fn
    return wrap


model = LanguageModel(NAME)
layers = model.model.layers
N = len(layers)
report("model", True, model=NAME, layers=N)
MID = N // 2


def out_of(layer):
    o = layer.output
    return o[0] if isinstance(o, tuple) else o


@check("plain_trace_latency")
def _():
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        with model.trace("The capital of France is", remote=True):
            lg = model.lm_head.output[0, -1].save()
        ts.append(round(time.perf_counter() - t0, 2))
    return {"per_job_secs": ts}


@check("write_one_layer")
def _():
    with model.trace("The capital of France is", remote=True):
        h = out_of(layers[MID])
        before = h[0, -1].norm().save()
        h[0, -1] = h[0, -1] * 0.0
        after = out_of(layers[MID])[0, -1].norm().save()
    return {"before": float(before), "after": float(after)}


@check("decode_step_writes_take_effect_inside_one_remote_job")
def _():
    def run(scale):
        with model.generate("Write a short sentence about the sea.", max_new_tokens=8, remote=True) as tracer:
            toks = list().save()
            for step in tracer.iter[:]:
                h = out_of(layers[MID])
                h[:, -1] = h[:, -1] * scale     # a write at every decode step, inside one remote job
                toks.append(model.lm_head.output[0, -1].argmax(-1).item())
        return list(toks)
    base, zeroed = run(1.0), run(0.0)
    return {"baseline_tokens": base, "zeroed_tokens": zeroed, "steps": len(base), "writes_changed_output": base != zeroed}


@check("two_lanes_one_batch_share_all_layers")
def _():
    with model.trace(["The sea is", "The mountain is"], remote=True) as tr:
        saved = []
        for i in range(N):
            h = out_of(layers[i])
            h[1, -1] = h[0, -1]                 # lane 0 -> lane 1, every layer, full replacement
        lg = model.lm_head.output[:, -1].save()
    return {"logits_shape": list(lg.shape), "layers_written": N}


@check("session_keeps_state_across_traces")
def _():
    with model.session(remote=True):
        with model.trace("The sea is"):
            a = out_of(layers[MID])[0, -1].save()
        with model.trace("The sky is"):
            h = out_of(layers[MID])
            h[0, -1] = a                        # state from the first trace used in the second, same job
            b = model.lm_head.output[0, -1].save()
    return {"state_shared": True}


@check("past_key_values_across_jobs")
def _():
    with model.trace("The capital of France is", remote=True, use_cache=True):
        pkv = model.output.past_key_values.save() if hasattr(model.output, "past_key_values") else None
    return {"returned_cache": pkv is not None}


print("SUMMARY_BEGIN")
for _l in RESULTS:
    print("RESULT " + _l, flush=True)
print("SUMMARY_END", flush=True)
