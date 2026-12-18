"""Generate candidate features, with an explicit row identity check on every reuse."""
import argparse
import time
import random
import numpy as np
import torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from src.features import lexical_features, RUNS


def build(split, stage):
    start = time.perf_counter()
    idx = np.load(RUNS / f"{stage}_{split}.npz")["idx"][:, :100]
    out = RUNS / f"{stage}_features_{split}.npz"
    if out.exists():
        assert np.array_equal(np.load(out)["idx"], idx)
        return
    x = lexical_features(split, idx)
    assert all(v.shape == idx.shape and not np.isinf(v).any() for v in x.values())
    np.savez(out, idx=idx, **x)
    print(split, stage, len(x), idx.shape, time.perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["stage1", "stage1_v2"])
    parser.add_argument("splits", nargs="+")
    args = parser.parse_args()
    for split in args.splits:
        build(split, args.stage)
