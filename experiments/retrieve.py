"""Build lexical scores, run the held-out retrieval comparison or save top-100 pools."""
import argparse
import time
import random
import numpy as np
import torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.retrieval import build_dense, build_lexical, retrieve
from src.train_reviews import simulation_split
from .competition import save_grid

A4 = {"meta": {"meta": 1}, "base": {"base": 1}, "fields": {"fields": 1},
      "blend": {"base": 1, "fields": 1}, "blend_meta": {"base": 2, "fields": 1, "meta": 0.5}}
A4B = {
    "C5": {"C5": 1}, "C6": {"C6": 1},
    "C6-val": {"base": 1, "C6": 3}, "C6-sim": {"base": 1, "C6": 1.5},
    "C10a": {"base": 1, "C5": 2, "C6": 1},
    "C10a-fields": {"base": 1, "C5": 2, "C6": 1, "fields": 0.1},
    "equal": {"base": 1, "C5": 1, "C6": 1},
    "equal-fields": {"base": 1, "C5": 1, "C6": 1, "fields": 0.1},
}


def evaluate(name, configs):
    gold = gold_indices(get_instances("val"))
    mask = simulation_split(get_instances("val"))[2]
    rows = []
    for split in ("val", "sim"):
        for key, weights in configs.items():
            tic = time.perf_counter()
            idx, _ = retrieve(split, weights)
            row = dict(split=split, variant=key, weights=str(weights),
                       **evaluate_ranking(idx, gold, (10, 50, 100, 200)), known="", unknown="")
            if split == "sim":
                hits = (idx[:, :10] == gold[:, None]).any(axis=1)
                row.update(known=hits[mask].mean(), unknown=hits[~mask].mean())
            row["seconds"] = time.perf_counter() - tic
            rows.append(row)
            print(row)
    save_grid(name, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["A4", "A4b", "lexical", "dense"])
    parser.add_argument("splits", nargs="*")
    args = parser.parse_args()
    start = time.perf_counter()
    for split in args.splits or ["val", "sim"]:
        if args.task in ("dense", "A4b"):
            build_dense(split, ("C5", "C6"))
        else:
            build_lexical(split)
    if args.task == "A4":
        evaluate("A4", A4)
    if args.task == "A4b":
        evaluate("A4b", A4B)
    print("seconds", time.perf_counter() - start)
