"""Matched feature exclusions in the joint ranker. Candidate membership stays fixed."""

import argparse
import csv
import random

from lightgbm import Booster
import numpy as np
import torch

from experiments.competition import save_grid
from src.config import RESULTS_DIR
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.finetune import MODEL_DIR
from src.fusion import rank_by
from src.large_inputs import RUNS
from src.stack import cross_fit
from src.train_reviews import simulation_records
from src.v2_meta import labelled_views, VIEWS

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def ablate(tag, encoders):
    idx, qid, x, y, columns, cut = labelled_views(encoders)
    queries = get_instances("val")
    gold, mask = gold_indices(queries), simulation_records(queries)[2]
    reference = []
    for i, split in enumerate(VIEWS):
        with np.load(RUNS / f"{tag}_{split}.npz") as f:
            assert np.array_equal(f["idx"], idx[:, i]) and np.array_equal(f["qid"], qid)
            assert np.array_equal(f["columns"], columns)
            reference.append(f["joint"])
            folds = f["fold"]
    reference = np.stack(reference, axis=1)
    times = ("days_", "time_overlap")
    context = times + ("rating_", "verified_gap", "helpful_gap")
    review_scores = ("BM25_review_", "C8_review_")
    remove = {
        "all": (),
        "no-review-stats": review_scores,
        "no-direct-time": times,
        "no-direct-context": context,
        "no-direct-known": context + ("has_known", "known", "expanded", "review_cos_z"),
        "no-direct-taxonomy": ("category",),
        "no-competition": tuple(columns[cut:]),
    }
    rows = []
    for variant, prefixes in remove.items():
        keep = np.array([not key.startswith(prefixes) for key in columns])
        if variant == "all":
            scores = reference
        else:
            assert not keep.all()
            scores, held = cross_fit(x[..., keep], y)
            assert np.array_equal(held, folds)
        for i, split in enumerate(VIEWS):
            ranked = rank_by(idx[:, i], scores[:, i])
            baseline = rank_by(idx[:, i], reference[:, i])
            hit = (ranked[:, :10] == gold[:, None]).any(1)
            original = (baseline[:, :10] == gold[:, None]).any(1)
            rows.append(
                dict(
                    split=split,
                    variant=variant,
                    features=keep.sum(),
                    **evaluate_ranking(ranked, gold, (10, 50, 100)),
                    known=hit[mask].mean() if split == "sim" else "",
                    unknown=hit[~mask].mean() if split == "sim" else "",
                    gained=(hit & ~original).sum(),
                    lost=(~hit & original).sum(),
                )
            )
            print(variant, split, keep.sum(), rows[-1]["R@10"], flush=True)
    save_grid(tag + "_ablation", rows)
    full = Booster(model_file=str(MODEL_DIR / f"{tag}_joint.txt"))
    assert full.num_feature() == len(columns)
    importance = full.feature_importance(importance_type="gain")
    splits = full.feature_importance(importance_type="split")
    with (RESULTS_DIR / f"{tag}_importance.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["feature", "split_count", "total_gain", "fraction"])
        for j in np.argsort(-importance, kind="stable"):
            writer.writerow(
                [columns[j], splits[j], importance[j], importance[j] / importance.sum()]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("encoders", nargs="+", choices=["BERT", "E4", "E5-warm"])
    args = parser.parse_args()
    ablate(args.tag, args.encoders)
