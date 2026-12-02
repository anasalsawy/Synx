"""``SYNX_MODEL=/path SYNX_API_KEYS=key:persona SYNX_DB=/data/memory.db python -m synx.server``
(CPU or GPU, one model). ``SYNX_LEARN_DIR=/data/adapters`` switches on per-turn learning behind the gate.
Without SYNX_DB it refuses to start: running without memory is not allowed (manual ch. 10)."""
import os

import torch
import uvicorn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .api import create_app
from .engine import Engine


def main() -> None:
    path = os.environ["SYNX_MODEL"]
    dtype = torch.float32 if not torch.cuda.is_available() else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    if torch.cuda.is_available():
        model = model.cuda()
    tok, engine, learner = AutoTokenizer.from_pretrained(path), Engine(model), None
    if os.environ.get("SYNX_LEARN_DIR"):
        from .learning import Learner
        learner = Learner(model, tok, os.environ["SYNX_LEARN_DIR"], engine=engine)
    uvicorn.run(create_app(engine, tok, learner=learner), host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
