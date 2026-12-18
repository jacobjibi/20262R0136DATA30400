"""Measure dense and hybrid retrieval, then freeze one candidate pool per split."""

import argparse
from itertools import product
import random
import time

import numpy as np
import torch

from experiments.competition import save_grid
from src.config import STUDENT_ID, SUBMISSION_DIR
from src.data import get_instances, gold_indices
from src.fusion import claims, rank_by, softmax_rows
from src.submit import write_submission
from src.train_reviews import simulation_records
from src.v2 import RUNS, broad, raw_scores, select
from src.v2_matching import floored

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

VARIANTS = {
    "A4c-in-pool": dict(bm25=0.5, w8=0, kr=0, fields=0, char=0, cat=0),
    "anchor": dict(kr=0, fields=0, char=0, cat=0),
    "plus-known": dict(fields=0, char=0, cat=0),
    "all": {},
    "C8-light": dict(w8=1),
    "C8-heavy": dict(w8=3),
    "C8-dominant": dict(w8=5),
    "less-BM25": dict(bm25=0.5),
    "more-BM25": dict(bm25=1.5),
    "no-known": dict(kr=0),
    "more-known": dict(kr=1),
    "no-char": dict(char=0),
    "more-char": dict(char=0.4),
    "no-fields": dict(fields=0),
    "no-category": dict(cat=0),
}


def metrics(ranks, mask):
    hits = ranks <= 10
    return {
        "R@10": hits.mean(),
        "MRR@10": np.where(hits, 1.0 / ranks, 0).mean(),
        "R@100": (ranks <= 100).mean(),
        "R@200": (ranks <= 200).mean(),
        "known": hits[mask].mean() if mask is not None else "",
        "unknown": hits[~mask].mean() if mask is not None else "",
    }


def grid():
    records = get_instances("val")
    gold = gold_indices(records)
    rows = []
    population = {}
    with np.load(RUNS / "stage1_v2_broad_train.npz") as f:
        training = dict(f)
    for key, settings in VARIANTS.items():
        other = raw_scores(training, **settings)
        for t in (0.75, 1, 1.5) if key == "all" else (1,):
            population[key, t] = claims(training["idx"], softmax_rows(other, t))
    del training, other
    for split in ("val", "sim"):
        mask = simulation_records(records)[2] if split == "sim" else None
        with np.load(RUNS / f"stage1_v2_ranks_{split}.npz") as r:
            for name, ranks in zip(r["columns"], r["ranks"].T):
                rows.append(
                    dict(split=split, variant=name, T=0, beta=0, floor=0, **metrics(ranks, mask))
                )
        with np.load(RUNS / f"stage1_v2_broad_{split}.npz") as f:
            fields = dict(f)
        idx = fields["idx"]
        for key, settings in VARIANTS.items():
            raw = raw_scores(fields, **settings)
            for t in (0.75, 1, 1.5) if key == "all" else (1,):
                p = softmax_rows(raw, t)
                mass = population[key, t] + claims(idx, p)
                for beta, floor in product((0, 0.5, 0.75, 1), (0.1, 0.25)):
                    if beta == 0 and (t != 1 or floor != 0.1):
                        continue
                    if key != "all" and (beta not in (0, 0.75) or floor != 0.1):
                        continue
                    score = np.log(p) - beta * np.log(np.maximum(floor, mass[idx]))
                    ranked = rank_by(idx, score)
                    hits = ranked == gold[:, None]
                    ranks = np.where(hits.any(1), hits.argmax(1) + 1, 501)
                    rows.append(
                        dict(
                            split=split,
                            variant=key,
                            T=t,
                            beta=beta,
                            floor=floor,
                            **metrics(ranks, mask),
                        )
                    )
        for k in ("R@10", "R@100"):
            print(k, max((r for r in rows if r["split"] == split), key=lambda r: r[k]))
    save_grid("stage1_v2", rows)


def freeze():
    # Highest mean R@100 across the two views, with the same weights in all splits.
    weights = VARIANTS["C8-heavy"]
    with np.load(RUNS / "stage1_v2_broad_train.npz") as f:
        extra = (f["idx"], raw_scores(f, **weights))
    select("train", extra[1], floored(*extra))
    for split in ("val", "sim", "test"):
        with np.load(RUNS / f"stage1_v2_broad_{split}.npz") as f:
            idx, raw = f["idx"], raw_scores(f, **weights)
        adjusted = floored(idx, raw, None if split == "test" else extra)
        select(split, raw, adjusted)
    with np.load(RUNS / "stage1_v2_test.npz") as f:
        assert np.array_equal(f["qid"], [r["query_id"] for r in get_instances("test")])
        ranked_idx = rank_by(f["idx"], f["selection"])
        assert np.array_equal(ranked_idx, f["idx"])
        previous = SUBMISSION_DIR / "S1v2-hub" / f"{STUDENT_ID}_final.csv"
        if not previous.exists():
            write_submission(ranked_idx, "S1v2-hub")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["broad", "grid", "freeze", "blind"])
    parser.add_argument("splits", nargs="*")
    args = parser.parse_args()
    start = time.monotonic()
    if args.task == "broad":
        for split in args.splits:
            broad(split)
    elif args.task == "grid":
        grid()
    elif args.task == "blind":
        # A sensitivity check where competitors may refer to a validation product.
        broad("blind")
        with np.load(RUNS / "stage1_v2_broad_blind.npz") as f:
            assert np.isnan(f["review_cos_z"]).all() and not f["known"].any()
            np.testing.assert_array_equal(f["expanded"], f["meta"])
            raw = raw_scores(f, **VARIANTS["C8-heavy"])
            select("blind", raw, floored(f["idx"], raw))
    else:
        freeze()
    print("seconds", time.monotonic() - start, flush=True)
