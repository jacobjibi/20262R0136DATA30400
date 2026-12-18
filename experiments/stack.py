"""OOF reranker comparisons. Do not mix the validation and simulated views."""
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
from src.features import RUNS
from src.fusion import hub_correct, rank_by
from src.stack import competitors, cross_fit, design
from src.train_reviews import simulation_split
from .competition import save_grid

ABLATIONS = {"scores": ["scores"], "fields": ["scores", "A4"],
             "category": ["scores", "A4", "D1"], "full": ["scores", "A4", "D1", "F3"]}


def measure(name, split, stage, encoders):
    start = time.perf_counter()
    gold = gold_indices(get_instances("val"))
    mask = simulation_split(get_instances("val"))[2]
    idx, x, families = design(split, stage, encoders)
    assert len(idx) == len(gold)
    y = (idx == gold[:, None]).astype(np.int32)
    assert y.sum(1).max() == 1
    extra = competitors(stage)
    rows = []

    def add(variant, ranked, seconds):
        m = evaluate_ranking(ranked, gold, (10, 50, 100))
        hits = (ranked[:, :10] == gold[:, None]).any(axis=1)
        row = dict(split=split, variant=variant, **m,
                   known=hits[mask].mean() if split == "sim" else "",
                   unknown=hits[~mask].mean() if split == "sim" else "", seconds=seconds)
        print(row)
        rows.append(row)

    for key in ("stage", "char", "category", "meta", "expanded", "corrected"):
        add(key+"-only", rank_by(idx, x[key]), 0)
    for key, names in ABLATIONS.items():
        tic = time.perf_counter()
        columns = [c for group in names for c in families[group]]
        X = np.stack([x[c] for c in columns], axis=-1, dtype=np.float32)
        oof, fold = cross_fit(X, y)
        add(key, rank_by(idx, oof), time.perf_counter() - tic)
        np.savez(RUNS / f"{name}_{key}_{split}.npz", idx=idx, scores=oof, fold=fold, columns=columns)
        tic = time.perf_counter()
        ranked, _ = hub_correct(idx, oof, T=1, beta=0.75, population=extra, tau=0.1)
        add(key+"-proxy", ranked, time.perf_counter() - tic)
        save_grid(f"{name}_{split}", rows)
    print("seconds", time.perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("split", choices=["val", "sim"])
    parser.add_argument("stage", choices=["stage1", "stage1_v2"])
    parser.add_argument("encoders", nargs="*")
    cfg = parser.parse_args()
    measure(cfg.name, cfg.split, cfg.stage, cfg.encoders)
