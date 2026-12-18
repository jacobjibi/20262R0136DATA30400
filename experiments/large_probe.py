"""Plan costs using original test candidates. Discard all untrained logits."""

import argparse
import random

import numpy as np
import torch

from src.data import get_instances
from src.large_fit import device_check
from src.large_inputs import Corpus, RUNS
from src.large_score import score
from src.rerank import CrossEncoder

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["E4", "E5"])
    parser.add_argument("batches", type=int, nargs="+")
    parser.add_argument("--bf16-weights", action="store_true")
    a = parser.parse_args()
    device = device_check()
    corpus = Corpus(a.name)
    model = CrossEncoder(corpus.backbone).eval().to(device)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    if a.bf16_weights:
        assert device == "cuda"
        model.bfloat16()
    with np.load(RUNS / "stage1_test.npz") as f:
        ids = f["idx"][:, :100]
    qid = np.array([t["query_id"] for t in get_instances("test")])
    print("backend", model.model.config._attn_implementation, "shape", ids.shape, flush=True)
    for batch in a.batches:
        score(a.name, model, corpus, "test", device, batch, 0, 1, True, (ids, qid))
        print("batch", batch, "peak GiB", torch.cuda.max_memory_allocated() / 2**30, flush=True)
