import os

import pytest
import torch

MODEL = os.environ.get("SYNX_MODEL", "/home/claude/realtest/model")


@pytest.fixture(scope="session")
def real():
    """The real Qwen3 model on CPU, float32 (the test box has no GPU)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    return model, tok
