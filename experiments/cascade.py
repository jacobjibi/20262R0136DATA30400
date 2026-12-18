"""Fit the nested shortlists and freeze the eligible test pairs."""

import argparse
import random

import numpy as np
import torch

from src.cascade import (
    NESTED,
    augment,
    cascade_oof,
    cascade_predict,
    nested_gates,
    read_scores,
    ENCODER,
    DEPTH,
    take,
    test_pool,
    top_columns,
    warm_fusion,
)
from experiments.competition import save_grid
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import zrows
from src.large_inputs import RUNS
from src.train_reviews import simulation_records
from src.v2_meta import VIEWS

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def check_gates(depth):
    rng = np.random.default_rng(42)
    prior = rng.normal(size=(5, 2, 100))
    e5 = rng.normal(size=prior.shape)
    x = rng.normal(size=(*prior.shape, 2)).astype(np.float32)
    head = top_columns(prior, depth)
    restricted = np.full_like(e5, np.nan)
    np.put_along_axis(restricted, head, take(e5, head), axis=-1)
    result, names = augment(x, prior, restricted, depth=depth)
    np.testing.assert_array_equal(result, augment(x, prior, e5, depth=depth)[0])
    assert len(names) == 7
    assert (np.isfinite(result[..., 2 + names.index(ENCODER)]).sum(-1) == depth).all()
    stage, bert = x[:, 0, :, 0], x[:, 0, :, 1]
    fused = warm_fusion(stage, bert, head[:, 0], restricted[:, 0])
    np.testing.assert_array_equal(fused, warm_fusion(stage, bert, head[:, 0], e5[:, 0]))
    original = warm_fusion(stage, bert, head[:, 0], bert)
    tail = np.isnan(restricted[:, 0])
    np.testing.assert_array_equal(fused[tail], original[tail])
    assert np.any(fused[~tail] != original[~tail])
    print("Metadata cascade ignores all unscored logits", flush=True)


def coverage(depth):
    """Measure the golds that remain reachable by each expensive pair scorer."""
    records = get_instances("val")
    gold, mask = gold_indices(records), simulation_records(records)[2]
    rows = []
    with np.load(NESTED) as f:
        assert np.array_equal(f["qid"], [t["query_id"] for t in records])
        outer = f["joint"][f["fold"], np.arange(len(gold))]
        idx = f["idx"]
    for i, split in enumerate(VIEWS):
        docs, prior = idx[:, i], outer[:, i]
        e5 = read_scores(ENCODER, split, 100, docs)
        first = top_columns(prior, depth)
        order = take(first, top_columns(take(e5, first), depth))
        for key, columns in (("BERT", first), (ENCODER, order)):
            candidates = take(docs, columns)
            groups = {"all": np.ones(len(gold), bool)}
            if split == "sim":
                groups.update(known=mask, unknown=~mask)
            for label, keep in groups.items():
                stats = evaluate_ranking(candidates[keep], gold[keep], (10, 16, 30, 35, depth))
                rows.append(dict(split=split, subset=label, variant=key, n=keep.sum(), **stats))
                assert stats["R@10"] <= stats["R@30"] <= stats["R@35"] <= stats[f"R@{depth}"]
                if label == "all":
                    print(split, key, stats, flush=True)
    save_grid("e6_v2_gates", rows)


def average(test):
    """Equal weights for the four combinations of E8 and extra pair-based BP features."""
    for split in ("test",) if test else VIEWS:
        target = RUNS / f"e6_v2_mean_{split}.npz"
        if target.exists():
            raise FileExistsError(target)
        common = ("idx", "qid", "encoder", "e5_depth", "adapter") + (() if test else ("fold",))
        shared = {}
        scores = {"joint": []} if test else {"joint": [], "raw": []}
        for suffix, evidence, bp in (
            ("d60", False, False),
            ("extra", True, False),
            ("bp", False, True),
            ("plus", True, True),
        ):
            with np.load(RUNS / f"e6_v2_{suffix}_{split}.npz") as f:
                assert f["encoder"] == ENCODER and f["adapter"] == "control" and f["e5_depth"] == 60
                assert f["evidence"] == evidence and f["warm_bp"] == bp
                for key in common:
                    value = f[key]
                    np.testing.assert_array_equal(shared.setdefault(key, value), value)
                for key, parts in scores.items():
                    values = f[key]
                    assert values.shape == shared["idx"].shape and np.isfinite(values).all()
                    parts.append(zrows(values))
        np.savez(target, **shared, **{k: np.mean(v, axis=0) for k, v in scores.items()})
        print(target.name, shared["idx"].shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task",
        choices=(
            "nested",
            "pool",
            "oof",
            "predict",
            "check",
            "coverage",
            "average",
            "average-test",
        ),
    )
    parser.add_argument("--tag", default="e6_v2")
    parser.add_argument("--adapter", choices=("control", "blind"), default="")
    parser.add_argument("--evidence", action="store_true")
    parser.add_argument("--warm-bp", action="store_true")
    parser.add_argument("--depth", type=int, choices=(50, 60), default=DEPTH)
    args = parser.parse_args()
    check_gates(args.depth)
    if args.task == "nested":
        nested_gates()
    elif args.task == "coverage":
        coverage(args.depth)
    elif args.task in ("average", "average-test"):
        average(args.task == "average-test")
    elif args.task == "oof":
        cascade_oof(args.tag, args.adapter, args.evidence, args.warm_bp, args.depth)
    elif args.task == "predict":
        cascade_predict(args.tag, args.adapter, args.evidence, args.warm_bp, args.depth)
    elif args.task == "pool":
        test_pool(args.depth)
