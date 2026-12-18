"""Verify the stored state dicts on an ordinary CPU, including the original BERT models."""

import argparse
import hashlib
import random

import numpy as np
import torch

from src.finetune import BiEncoder, MODEL_DIR
from src.large_inputs import NAMES, PRETRAINED, RUNS, TAGS
from src.packed import PackedRanker
from src.rerank import CrossEncoder
from src.taxonomy import LabelGCN

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

FILES = dict(C5="biencoder_best", C6="biencoder2_best", D1="D1", **TAGS)
FILES["BERT"] = "cross_encoder"
FILES.update({"C9-control": "c9_control", "C9-blind": "c9_blind"})


def verify(name, recovery=False):
    path = MODEL_DIR / f"{FILES[name]}.pt"
    if recovery:
        assert name == "E5-warm"
        path = RUNS / f"{FILES[name]}_recovery.pt"
    with path.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    state = torch.load(path, weights_only=True, map_location="cpu")
    if recovery:
        n = len(state["losses"])
        assert n in (750, 1500, 2250, 3000, 3750) and np.isfinite(state["losses"]).all()
        assert (state["epoch"] - 1) * 18000 + state["offset"] == n * 8
        assert state["schedule"]["last_epoch"] == n
        assert all(int(s["step"]) == n for s in state["optimizer"]["state"].values())
        np.testing.assert_array_equal(np.sort(state["order"].numpy()), np.arange(18000))
        rng = np.random.default_rng(42)
        for key in ("sampler", "shuffle"):
            rng.bit_generator.state = state[key]
        torch.set_rng_state(state["cpu_rng"])
        print("verified recovery state at update", n, flush=True)
        state = state["model"]
    if name in ("C9-control", "C9-blind"):
        model = torch.nn.Linear(1024, 1024, bias=False)
    elif name == "D1":
        n, d = state["leaves"].shape
        model = LabelGCN(torch.zeros(1, d), torch.zeros(1, dtype=torch.long), torch.eye(n))
    else:
        backbone = PRETRAINED / NAMES.get(name, NAMES["BERT"])
        if name in ("C5", "C6", "C8"):
            model = BiEncoder(backbone)
        elif name in ("E7", "E5-warm"):
            model = PackedRanker(backbone)
        else:
            model = CrossEncoder(backbone)
    model.load_state_dict(state, strict=True)
    assert all(torch.isfinite(t).all() for t in state.values())
    print(name, path.name, path.stat().st_size, digest, len(state), "finite tensors", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=FILES)
    parser.add_argument("--recovery", action="store_true")
    args = parser.parse_args()
    for model_name in args.names:
        verify(model_name, args.recovery)
