"""Measure the number of held-out golds at risk before spending on the next encoder."""

import argparse
import random

import numpy as np
import torch

from experiments.competition import save_grid
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import rank_by
from src.large_inputs import RUNS
from src.train_reviews import simulation_records

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def coverage(tag):
    val = get_instances("val")
    gold = gold_indices(val)
    held = simulation_records(val)[2]
    sizes = (10, 16, 20, 25, 30, 35, 40, 50, 60, 75, 100)
    rows = []
    for split in ("val", "sim"):
        with np.load(RUNS / f"{tag}_final_{split}.npz") as f:
            assert np.array_equal(f["qid"], [r["query_id"] for r in val])
            ranked = rank_by(f["idx"], f["scores"])
            assert ranked.shape == (len(val), 100)
        sections = {"all": np.ones(len(val), bool)}
        if split == "sim":
            sections.update(known=held, unknown=~held)
        for label, mask in sections.items():
            m = evaluate_ranking(ranked[mask], gold[mask], sizes)
            assert np.all(np.diff([m[f"R@{k}"] for k in sizes]) >= 0)
            rows.append(dict(split=split, subset=label, n=mask.sum(), **m))
            print(split, label, m, flush=True)
    save_grid(tag + "_coverage", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    coverage(parser.parse_args().tag)
