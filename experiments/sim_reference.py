"""Reproduce the E3 recipe on the exact simulated split used by the new rankers."""

import argparse
import random

import numpy as np
import torch

from experiments.baseline import population
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import fuse_scores, hub_correct, rank_by
from src.large_fit import device_check
from src.large_inputs import Corpus, RUNS
from src.large_score import load_cross, score
from src.train_reviews import simulation_records

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["BERT"])
    parser.add_argument("batch", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    records = get_instances("val")
    gold = gold_indices(records)
    mask = simulation_records(records)[2]
    with np.load(RUNS / "bert_v2_reference_pool.npz") as f:
        idx, qid, first = f["idx"], f["qid"], f["scores"]
    assert idx.shape == first.shape == (2000, 50)
    assert np.array_equal(qid, [t["query_id"] for t in records])
    target = RUNS / "bert_v2_reference_sim.npz"
    device = device_check()
    corpus = Corpus("BERT")
    model = load_cross("BERT", corpus, device)
    score("BERT", model, corpus, "sim", device, args.batch, 0, 1, args.smoke, (idx, qid), target)
    if not args.smoke:
        with np.load(target) as f:
            assert np.array_equal(idx, f["idx"]) and np.array_equal(qid, f["qid"])
            fused = fuse_scores(first, f["ce"], 0.5)
        raw = rank_by(idx, fused)
        adjusted, _ = hub_correct(idx, fused, population=population())
        for label, ranked in (("sim", raw), ("sim-20k", adjusted)):
            hits = (ranked[:, :10] == gold[:, None]).any(1)
            print(
                label,
                evaluate_ranking(ranked, gold, (10, 50)),
                "known",
                hits[mask].mean(),
                "unknown",
                hits[~mask].mean(),
                flush=True,
            )
