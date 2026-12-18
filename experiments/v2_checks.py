"""Small reproducibility and leakage checks for the second-stage ranking code."""

import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from experiments.baseline import original, population
from experiments import packed
from src.data import load_catalog
from src.features import rival_stats
from src.finetune import norm_title
from src.fusion import claims, fuse_scores, rank_by, softmax_rows
from src.packed import prefix_order, refine, rematch, unseen_mass
from src.stack import cross_fit
from src.v2 import catalog_rank, category
from src.v2_matching import constrained, floored

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def check_mass():
    ids = np.array([[7, 10, 11, 12], [7, 10, 14, 15], [7, 11, 16, 17], [7, 11, 18, 19]])
    s = np.array([[10.0, 9, 1, 1], [9, 9, 1, 0], [10, 9, 1, 1], [10, 9, 1, 2]])
    for t in (0.5, 0.75, 1, 1.25):
        prob, largest = constrained(ids, s, temperature=t, iterations=5)
        assert np.allclose(prob.sum(1), 1) and largest <= 1 + 1e-9
        subset, _ = constrained(ids[:2], s[:2], (ids[2:], s[2:]), temperature=t, iterations=5)
        np.testing.assert_array_equal(prob[:2], subset)
        raw = softmax_rows(s, t)
        np.testing.assert_allclose(
            floored(ids, s, temperature=t),
            np.log(raw) - 0.75 * np.log(np.maximum(0.1, claims(ids, raw)[ids])),
        )
    first = rival_stats(ids, None, [("s", s)])
    second = rival_stats(ids[:2], ids[2:], [("s", s)])
    for name, value in first.items():
        np.testing.assert_array_equal(value[:2], second[name])
    assert np.array_equal(catalog_rank(s, np.array([1, 1, 3, 2])), [2, 2, 4, 4])
    # Every candidate of the first row starts overloaded. The others have spare choices.
    congested = np.array([[0, 1], [0, 2], [0, 3], [1, 4], [1, 5]])
    values = np.array([[0, 0], [1, 0], [1, 0], [1, 0], [1, 0]])
    p, peak = constrained(congested, values, temperature=0.5, iterations=1)
    assert np.allclose(p.sum(1), 1) and peak <= 1 + 1e-9
    idx, first, ce = original("val")
    p, peak = constrained(idx, fuse_scores(first, ce, 0.5), population(), 0.5, 1, 5)
    assert p.shape == (2000, 50)
    print("20k stress check", "peak", peak, "max row error", abs(p.sum(1) - 1).max(), flush=True)
    print("Mass, indexing and tie checks passed", flush=True)


def check_folds():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 100, 3)).astype(np.float32)
    y = (np.arange(100)[None, :] == x[:, :, 0].argmax(1)[:, None]).astype(np.int32)
    y[:10] = 0
    predictions, folds = cross_fit(x, y, trees=2)
    assert np.all(np.bincount(folds) == 20) and np.isfinite(predictions).all()
    changed = y.copy()
    changed[folds == 0] = np.roll(changed[folds == 0], 1, axis=1)
    other, _ = cross_fit(x, changed, trees=2)
    np.testing.assert_array_equal(predictions[folds == 0], other[folds == 0])
    paired = np.stack([x, x[:, ::-1]], axis=1)
    labels = np.stack([y, y[:, ::-1]], axis=1)
    joint, ids = cross_fit(paired, labels, trees=2)
    assert np.array_equal(folds, ids) and joint.shape == labels.shape
    labels[folds == 0, 1] = changed[folds == 0, ::-1]
    changed_joint, _ = cross_fit(paired, labels, trees=2)
    np.testing.assert_array_equal(joint[folds == 0], changed_joint[folds == 0])
    print("Fold exclusion and missing-gold checks passed", flush=True)


def check_prefix():
    docs = np.arange(60).reshape(3, 20)
    scores = np.random.default_rng(42).normal(size=docs.shape)
    initial = rank_by(docs, scores)
    head = initial[:, :16]
    opposite = np.broadcast_to(np.arange(16), head.shape)
    for w, expected in ((0, head), (1, head[:, ::-1])):
        ranked = rank_by(docs, prefix_order(docs, scores, head, opposite, w))
        np.testing.assert_array_equal(ranked[:, :16], expected)
        np.testing.assert_array_equal(ranked[:, 16:], initial[:, 16:])
        prob = softmax_rows(scores, 1)
        np.testing.assert_array_equal(unseen_mass(docs, prob, []), np.ones((3, 1)))
        np.testing.assert_allclose(unseen_mass(docs, prob, docs[:, 0]).ravel(), 1 - prob[:, 0])
        flat, _ = refine(docs, prob, head, np.ones_like(head), w, additive=True)
        np.testing.assert_allclose(flat, prob, atol=1e-14)
        result, peak = refine(docs, prob, head[:2], opposite[:2], w)
        vector, _ = refine(docs, prob, head[:2], opposite[:2], np.full((2, 1), w))
        np.testing.assert_array_equal(result, vector)
        np.testing.assert_allclose(result[2], prob[2], atol=1e-14)
        np.testing.assert_allclose(result.sum(1), 1)
        assert peak <= 1 + 1e-9
        columns = np.argsort(-prob[:2], axis=1)[:, :16]
        within = rank_by(head[:2], np.take_along_axis(result[:2], columns, 1))
        np.testing.assert_array_equal(within, expected[:2])
    contested = docs.copy()
    contested[:, 0] = 0
    prob, _ = constrained(contested, scores)
    products = rank_by(contested, prob)[:2, :16]
    updated, peak = refine(contested, prob, products, (products == 0) * 10, 1.0)
    np.testing.assert_allclose(updated.sum(1), 1)
    assert peak <= 1 + 1e-9
    for t in (0.7, 1.0, 1.2):
        recalibrated, peak = rematch(contested, prob, t)
        assert peak <= 1 + 1e-9
        np.testing.assert_allclose(recalibrated.sum(1), 1)
        if t == 1:
            np.testing.assert_allclose(recalibrated, prob, atol=1e-9)
    with np.testing.assert_raises(AssertionError):
        refine(contested, prob, products[:, ::-1], opposite[:2], 0.5)
    print("Packed identity, reversal, alignment, rival and capacity checks passed", flush=True)


def check_shards():
    """Use marker positions as mock scores to test every permutation and a short final batch."""

    class Markers(torch.nn.Module):
        def forward(self, positions, **unused):
            return positions.float()

    n = 69
    idx = np.arange(n * 100).reshape(n, 100)
    corpus = packed.Corpus("E7")
    with (
        TemporaryDirectory() as work,
        patch.multiple(
            packed,
            RUNS=Path(work),
            MODEL_DIR=Path(work),
            Corpus=lambda _: corpus,
            PackedRanker=lambda _: Markers(),
            device_check=lambda: "cpu",
            inputs=lambda *_: [("joint", idx, np.arange(n), -idx)],
        ),
    ):
        torch.save({}, Path(work) / f"{packed.TAGS['E7']}.pt")
        for tag, part in (("whole", None), ("split", 1), ("split", 2)):
            packed.score(tag, 32, ["test"], False, 0.75, 3, True, part)
        with (
            np.load(Path(work) / "e7_packed_whole_test.npz") as full,
            np.load(Path(work) / "e7_packed_split_test.npz") as split,
        ):
            assert full["joint"].shape == (3, n, 16) and full.files == split.files
            for key in full.files:
                np.testing.assert_array_equal(full[key], split[key])
    print("Sequential E7 shards match all three uninterrupted orders", flush=True)


if __name__ == "__main__":
    check_mass()
    check_folds()
    check_prefix()
    check_shards()
    counts = Counter(norm_title(c["title"]) for c in load_catalog())
    print("maximum equal-title count", max(counts.values()), flush=True)
    idx = np.tile([0, 1, 2], (18000, 1))
    agreement = category("train", idx)
    assert agreement.shape == idx.shape and ((0 <= agreement) & (agreement <= 1)).all()
    print("D1 training posterior check passed", flush=True)
