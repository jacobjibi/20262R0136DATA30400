"""Measure E3b versus its own stage 1, with and without global competition."""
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
from src.fusion import capped_sinkhorn, claims, fuse_scores, rank_by, softmax_rows
from .baseline import RUNS, population
from .competition import save_grid


def evaluate():
    st = np.load(RUNS / "stage1_val.npz")
    ce = np.load(RUNS / "E3b_val.npz")
    idx = st["idx"]
    assert np.array_equal(idx, ce["idx"])
    gold = gold_indices(get_instances("val"))
    other, other_s = population()
    rows = []

    def add(method, scores, alpha, t=0, b=0, tau=0, steps=0):
        out = evaluate_ranking(rank_by(idx, scores), gold, (10, 50, 100))
        rows.append(dict(method=method, alpha=alpha, T=t, beta=b, tau=tau, steps=steps, **out))

    add("ce", ce["ce"], "only")
    for a in (0, 0.25, 0.5, 0.75, 1, 1.5, 2):
        f = fuse_scores(st["scores"], ce["ce"], a)
        add("none", f, a)
        for t in (0.5, 0.75, 1, 1.25, 1.5):
            p = softmax_rows(f, t)
            op = softmax_rows(other_s, t)
            mass = (claims(idx, p) + claims(other, op))[idx]
            for b, tau in product((0.5, 0.75, 1), (0, 0.05, 0.1, 0.25, 1)):
                add("floor", np.log(p) - b * np.log(np.maximum(tau, mass)), a, t, b, tau, 1)
            # Padded entries have zero probability, so they cannot claim a product.
            both = np.vstack((idx, np.pad(other, ((0, 0), (0, 50)))))
            probs = np.vstack((p, np.pad(op, ((0, 0), (0, 50)))))
            for cap in (0.75, 1):
                r = capped_sinkhorn(both, probs, cap=cap, steps=5)
                add("iter", r[:len(idx)], a, t, 1, cap, 5)
    save_grid("E3b", rows)
    for method in ("ce", "none", "floor", "iter"):
        print(max((r for r in rows if r["method"] == method), key=lambda r: (r["R@10"], r["MRR@10"])))


if __name__ == "__main__":
    start = time.perf_counter()
    evaluate()
    print("seconds", time.perf_counter() - start)
