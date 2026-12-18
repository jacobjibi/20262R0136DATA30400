"""Compare review sets without assuming that query and evidence have the same size."""

import random

import numpy as np
import torch

from experiments.competition import save_grid
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import rank_by
from src.stack import competitors, cross_fit
from src.train_reviews import evidence, simulation_records
from src.v2_matching import constrained
from src.v2_meta import labelled_views, VIEWS

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def discrepancy(a, b):
    """Scale cross-set distances by their own average to compare broad and narrow spans."""
    delta = a[:, :, None] - b[:, None, :]
    d = abs(delta)
    scale = np.maximum(d.mean((1, 2)), 1e-12)
    within = sum(abs(x[:, :, None] - x[:, None, :]).mean((1, 2)) for x in (a, b))
    nearest = (d.min(1).mean(1) + d.min(2).mean(1)) / 2
    return np.column_stack(
        [abs(np.sign(delta).mean((1, 2))), nearest / scale, (2 * d.mean((1, 2)) - within) / scale]
    )


def context(split, idx):
    records, known = evidence(split)
    features = np.full((*idx.shape, 9), np.nan, np.float32)
    if not known:
        return features
    rows = np.array(sorted(known))
    i, j = np.nonzero(np.isin(idx, rows))
    k = np.searchsorted(rows, idx[i, j])
    assert np.array_equal(rows[k], idx[i, j])
    for column, key in enumerate(("timestamp", "helpful_vote", "rating")):

        def values(groups):
            x = np.array([[r[key] for r in group] for group in groups], np.float64)
            return np.log1p(x) if key == "helpful_vote" else x

        a = values(t["reviews"] for t in records)
        b = values(known[row] for row in rows)
        for start in range(0, len(k), 20000):
            s = slice(start, start + 20000)
            features[i[s], j[s], 3 * column : 3 * column + 3] = discrepancy(a[i[s]], b[k[s]])
    assert np.isfinite(features).sum() == 9 * len(k)
    return features


def compare():
    sets = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    assert (discrepancy(sets, sets) == 0).all()
    np.testing.assert_allclose(discrepancy(sets, sets[:, :2]), discrepancy(sets[:, :2], sets))
    idx, _, x, y, _, _ = labelled_views(["BERT"])
    add = np.stack([context(split, idx[:, i]) for i, split in enumerate(VIEWS)], axis=1)
    assert np.isnan(add[:, 0]).all()
    val = get_instances("val")
    gold, known = gold_indices(val), simulation_records(val)[2]
    extra = competitors("stage1_v2")
    results = []
    for variant, count in (("matched", 0), ("time", 3), ("time-votes", 6), ("all", 9)):
        scores, folds = cross_fit(np.concatenate((x, add[..., :count]), axis=-1), y)
        assert np.array_equal(np.bincount(folds), [400] * 5)
        for i, split in enumerate(VIEWS):
            capped, peak = constrained(idx[:, i], scores[:, i], extra, 0.75, 1, 30)
            for key, s in (("joint", scores[:, i]), ("cap", capped)):
                rank = rank_by(idx[:, i], s)
                hit = (rank[:, :10] == gold[:, None]).any(1)
                results.append(
                    dict(
                        split=split,
                        variant=variant,
                        adjustment=key,
                        added=count,
                        **evaluate_ranking(rank, gold, (10, 50, 100)),
                        known=hit[known].mean() if split == "sim" else "",
                        unknown=hit[~known].mean() if split == "sim" else "",
                        peak=peak if key == "cap" else "",
                    )
                )
                print(variant, split, key, hit.mean(), flush=True)
    save_grid("e6_bertv2_context", results)


if __name__ == "__main__":
    compare()
