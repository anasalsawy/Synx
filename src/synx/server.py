"""``SYNX_MODEL=/path SYNX_API_KEYS=key:persona python -m synx.server`` (CPU or GPU, one model)."""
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
    uvicorn.run(create_app(Engine(model), AutoTokenizer.from_pretrained(path)),
                host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
