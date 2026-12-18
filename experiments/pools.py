"""Measure competition before the top-100 cutoff. Retain the raw first-stage scores."""
import argparse
import time
from itertools import product
import random
import numpy as np
import torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import claims, rank_by, softmax_rows
from src.retrieval import retrieve
from src.train_reviews import simulation_split
from .baseline import RUNS
from .competition import save_grid

WEIGHTS = {"A4c": {"base": 1, "C5": 2, "C6": 1}}


def raw(name, split):
    cache = RUNS / f"{name}_raw_{split}.npz"
    if not cache.exists():
        idx, scores = retrieve(split, WEIGHTS[name], k=500)
        np.savez(cache, idx=idx, scores=scores)
    with np.load(cache) as f:
        return f["idx"], f["scores"]


def measure(name):
    gold = gold_indices(get_instances("val"))
    mask = simulation_split(get_instances("val"))[2]
    extra, other = raw(name, "train")
    rows = []
    for split in ("val", "sim"):
        idx, s = raw(name, split)
        for t in (0.75, 1, 1.5, 2, 3):
            p = softmax_rows(s, t)
            c = claims(idx, p) + claims(extra, softmax_rows(other, t))
            for beta, tau in product((0, 0.25, 0.5, 0.75, 1), (0, 0.05, 0.1, 0.25)):
                if not beta and (tau or t != 1):
                    continue
                new = np.log(p) - beta * np.log(np.maximum(tau, c[idx]))
                ranked = rank_by(idx, new)
                row = dict(split=split, T=t, beta=beta, tau=tau,
                           **evaluate_ranking(ranked, gold, (10, 50, 100, 200)), known="", unknown="")
                if split == "sim":
                    hits = (ranked[:, :10] == gold[:, None]).any(axis=1)
                    row.update(known=hits[mask].mean(), unknown=hits[~mask].mean())
                rows.append(row)
        for k in (10, 100):
            print(split, k, max((r for r in rows if r["split"] == split),
                                key=lambda r: (r[f"R@{k}"], r["R@10"])))
    save_grid(name, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=WEIGHTS)
    args = parser.parse_args()
    start = time.perf_counter()
    measure(args.name)
    print("seconds", time.perf_counter() - start)
