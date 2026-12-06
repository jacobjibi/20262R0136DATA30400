"""Ranking metrics (adapted from the P4a example solution).

Each query has exactly one correct product, so Recall@k is a hit rate and
MRR@k is the reciprocal rank of that single product.
"""
import numpy as np


def ranks_of_gold(ranked: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """1-based rank of the gold item in each row of ``ranked`` (0 if absent)."""
    hits = ranked == gold[:, None]
    found = hits.any(axis=1)
    return np.where(found, hits.argmax(axis=1) + 1, 0)


def evaluate_ranking(ranked: np.ndarray, gold: np.ndarray, ks=(10, 100, 200), suffix="") -> dict:
    r = ranks_of_gold(ranked, gold)
    out = {}
    for k in ks:
        if k <= ranked.shape[1]:
            out[f"R@{k}{suffix}"] = float(((r > 0) & (r <= k)).mean())
    in10 = (r > 0) & (r <= 10)
    out[f"MRR@10{suffix}"] = float(np.where(in10, 1.0 / np.maximum(r, 1), 0.0).mean())
    return out


def print_metrics(name: str, m: dict) -> None:
    print(f"{name:<40} " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))
