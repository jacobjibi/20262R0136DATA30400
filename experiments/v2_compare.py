"""Paired changes on development labels. Both models see the same query views."""

import argparse
import csv
import random

import numpy as np
import torch

from experiments.baseline import original, population
from experiments.competition import save_grid
from src.config import RESULTS_DIR
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking, ranks_of_gold
from src.final_pipeline import capped
from src.fusion import fuse_scores, hub_correct, rank_by
from src.large_inputs import RUNS
from src.train_reviews import simulation_records

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def reference(split, qid):
    if split == "val":
        idx, first, ce = original(split)
    else:
        with (
            np.load(RUNS / "bert_v2_reference_pool.npz") as pool,
            np.load(RUNS / "bert_v2_reference_sim.npz") as ref,
        ):
            idx, first, ce = pool["idx"], pool["scores"], ref["ce"]
            assert np.array_equal(idx, ref["idx"])
            assert np.array_equal(pool["qid"], qid) and np.array_equal(ref["qid"], qid)
    fused = fuse_scores(first, ce, 0.5)
    return rank_by(idx, fused), hub_correct(idx, fused, population=population())[0]


def compare(tag, other=None, temperature=None, other_temperature=0.75):
    records = get_instances("val")
    gold = gold_indices(records)
    qid = [r["query_id"] for r in records]
    known = simulation_records(records)[2]
    rows, plain, views = [], [], []
    for split in ("val", "sim"):

        def ranking(key, t):
            idx, ids, prob, _ = capped(key, split, t)
            assert np.array_equal(ids, qid)
            return rank_by(idx, prob)

        if other:
            base = ranking(other, other_temperature)
        else:
            raw, base = reference(split, qid)
            if tag == "baseline":
                for key, rank in (("E3", raw), ("E3-hub", base)):
                    hit = (rank[:, :10] == gold[:, None]).any(1)
                    plain.append(
                        dict(
                            split=split,
                            variant=key,
                            population=2000 if key == "E3" else 20000,
                            **evaluate_ranking(rank, gold, (10, 50)),
                            known=hit[known].mean() if split == "sim" else "",
                            unknown=hit[~known].mean() if split == "sim" else "",
                        )
                    )
                continue
        if temperature is not None:
            result = ranking(tag, temperature)
        else:
            with np.load(RUNS / f"{tag}_final_{split}.npz") as final:
                assert np.array_equal(final["qid"], qid) and np.isfinite(final["scores"]).all()
                result = rank_by(final["idx"], final["scores"])
        before, after = [np.isin(ranks_of_gold(r, gold), np.arange(1, 11)) for r in (base, result)]
        views.append((before, after))
        if not other and split == "val":
            assert before.sum() == 1423
        subsets = {"all": np.ones(len(gold), bool)}
        if split == "sim":
            subsets.update(known=known, unknown=~known)
        for label, mask in subsets.items():
            a, b = before[mask], after[mask]
            gained, lost = int((~a & b).sum()), int((a & ~b).sum())
            delta = b.astype(int) - a.astype(int)
            assert gained - lost == delta.sum()
            rows.append(
                dict(
                    split=split,
                    subset=label,
                    n=len(a),
                    reference=a.mean(),
                    final=b.mean(),
                    gained=gained,
                    lost=lost,
                    delta=delta.mean(),
                    paired_se=delta.std(ddof=1) / np.sqrt(len(a)),
                )
            )
            print(rows[-1], flush=True)
    if plain:
        assert len(plain) == 4 and plain[1]["R@10"] == 0.7115 and plain[3]["R@10"] == 0.628
        save_grid("e3_reference", plain)
        return
    # Both views use the same labels. Count each query once in the paired standard error.
    a, b = np.mean(views, axis=0)
    delta = b - a
    np.testing.assert_allclose(delta.mean(), np.mean([r["delta"] for r in rows[:2]]), atol=1e-14)
    rows.append(
        dict(
            split="paired",
            subset="query-mean",
            n=len(delta),
            reference=a.mean(),
            final=b.mean(),
            gained=int((delta > 0).sum()),
            lost=int((delta < 0).sum()),
            delta=delta.mean(),
            paired_se=delta.std(ddof=1) / np.sqrt(len(delta)),
        )
    )
    print(rows[-1], flush=True)
    suffix = f"_vs_{other}" if other else ""
    with (RESULTS_DIR / f"{tag}{suffix}_paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--other")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--other-temperature", type=float, default=0.75)
    args = parser.parse_args()
    compare(args.tag, args.other, args.temperature, args.other_temperature)
