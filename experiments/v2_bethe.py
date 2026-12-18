"""Compare sparse BP to exact enumeration and to the public reference recipe."""

from itertools import product
import random
import time

import numpy as np
import torch

from experiments.baseline import original, population
from experiments.competition import save_grid
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import fuse_scores, rank_by, zrows
from src.large_inputs import RUNS
from src.train_reviews import evidence, simulation_records
from src.v2_matching import bethe

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def check_small():
    for cyclic in (False, True):
        ids = np.array([[0, 1, 2], [2, 1 if cyclic else 3, 4]])
        scores = np.array([[1.0, 4, 3], [3, 2, 1]])
        # Divide matched weights by slack. The product of all slacks cancels.
        weights = np.exp(zrows(scores)) / np.where(ids == 1, 1, 2)
        exact = np.zeros_like(scores)
        for a, b in product(range(3), repeat=2):
            if ids[0, a] != ids[1, b]:
                exact[[0, 1], [a, b]] += weights[0, a] * weights[1, b]
        exact /= exact.sum(1, keepdims=True)
        approx, odds, other, diag = bethe(ids, scores, seen=[1], ratio=2, steps=120)
        np.testing.assert_allclose(approx, 1 / (1 + np.exp(-odds)))
        np.testing.assert_allclose(other[0, 2], approx[1, 0])
        assert diag["row_error"] < 1e-9 and diag["max_mass"] <= 1 + 1e-9
        if not cyclic:
            np.testing.assert_allclose(approx, exact, atol=1e-10)
        print("cycle", cyclic, "max exact difference", abs(approx - exact).max(), flush=True)


def evaluate():
    records = get_instances("val")
    gold = gold_indices(records)
    mask = simulation_records(records)[2]
    extra = population()
    results = []
    for split in ("val", "sim"):
        seen = list(evidence(split)[1])
        if split == "val":
            idx, raw, ce = original(split)
        else:
            with (
                np.load(RUNS / "bert_v2_reference_pool.npz") as pool,
                np.load(RUNS / "bert_v2_reference_sim.npz") as f,
            ):
                idx, raw, ce = pool["idx"], pool["scores"], f["ce"]
                assert np.array_equal(f["idx"], idx) and np.array_equal(f["qid"], pool["qid"])
        fused = fuse_scores(raw, ce, 0.5)
        for beta, ratio in product((0.5, 1, 1.5, 2, 3), (1, 1.5, 2) if seen else (1,)):
            start = time.monotonic()
            prob, _, _, diag = bethe(idx, fused, extra, beta, seen, ratio)
            elapsed = time.monotonic() - start
            ranked = rank_by(idx, prob)
            hits = (ranked[:, :10] == gold[:, None]).any(1)
            results.append(
                dict(
                    split=split,
                    beta=beta,
                    ratio=ratio,
                    steps=35,
                    seconds=elapsed,
                    **diag,
                    **evaluate_ranking(ranked, gold, (10, 50)),
                    known=hits[mask].mean() if seen else "",
                    unknown=hits[~mask].mean() if seen else "",
                )
            )
        print(
            split,
            max((r for r in results if r["split"] == split), key=lambda r: r["R@10"]),
            flush=True,
        )
    save_grid("bethe_reference", results)


if __name__ == "__main__":
    check_small()
    evaluate()
