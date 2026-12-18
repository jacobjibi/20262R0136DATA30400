"""One-sided versus symmetric mass correction, measured on the same held-out queries."""
import csv
import time
from itertools import product
import random
import numpy as np
import torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from src.config import RESULTS_DIR
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import capped_sinkhorn, claims, fuse_scores, rank_by, softmax_rows
from .baseline import original, population


def grid(idx, first, ce, extra, gold):
    n = len(idx)
    all_idx = np.vstack([idx, extra[0]])
    for T in (0.5, 0.75, 1.0, 1.25, 1.5):
        pop = softmax_rows(extra[1], T)
        for alpha in (0.25, 0.5, 0.75, 1.0):
            p = softmax_rows(fuse_scores(first, ce, alpha), T)
            full = np.vstack([p, pop])
            mass = claims(all_idx, full)[idx]
            for tau, beta in product((0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1), (0.5, 0.75, 1, 1.25)):
                s = np.log(p) - beta * np.log(np.maximum(tau, mass))
                yield dict(method="floor", alpha=alpha, T=T, beta=beta, cap=tau, steps=1,
                           **evaluate_ranking(rank_by(idx, s), gold, ks=(10, 50, 100)))
            for cap in (0.5, 0.75, 1.0):
                current = full
                last = 0
                for it in (1, 3, 7, 15):
                    current = capped_sinkhorn(all_idx, current, cap, it - last)
                    last = it
                    yield dict(method="capped", alpha=alpha, T=T, beta=1, cap=cap, steps=it,
                               **evaluate_ranking(rank_by(idx, current[:n]), gold, ks=(10, 50, 100)))


def save_grid(name, rows):
    with (RESULTS_DIR / f"{name}_grid.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    start = time.perf_counter()
    rows = list(grid(*original("val"), population(), gold_indices(get_instances("val"))))
    save_grid("F3b", rows)
    for method in ("floor", "capped"):
        for cap in sorted({r["cap"] for r in rows if r["method"] == method}):
            print(max((r for r in rows if r["method"] == method and r["cap"] == cap),
                      key=lambda r: (r["R@10"], r["MRR@10"])))
    print("Elapsed seconds", time.perf_counter() - start)
