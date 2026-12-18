"""Evaluate a trained encoder by query range, then verify every ID when merging."""

import argparse
import random

import numpy as np
import torch

from src.large_fit import device_check
from src.large_inputs import Corpus
from src.large_score import scoring_pool, load_cross, merge, score

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["E4", "E5", "E5-warm", "BERT"])
    parser.add_argument("batch", type=int)
    parser.add_argument("splits", nargs="+", choices=["val", "sim", "test", "blind"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--depth", type=int, default=100, choices=(50, 60, 100))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--merge", action="store_true")
    a = parser.parse_args()
    assert 0 <= a.shard < a.count
    if a.merge:
        for split in a.splits:
            merge(a.name, split, a.count, a.depth)
    else:
        device = device_check()
        corpus = Corpus(a.name)
        model = load_cross(a.name, corpus, device)
        for split in a.splits:
            score(
                a.name,
                model,
                corpus,
                split,
                device,
                a.batch,
                a.shard,
                a.count,
                a.smoke,
                scoring_pool(a.name, split, a.depth),
            )
        if a.smoke and a.name == "E5-warm" and "val" in a.splits:
            from experiments.pair_transfer import probe

            probe((model, corpus, device))
