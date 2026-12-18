"""E8. Learn whether two sets of reviews are consistent with one product."""

import argparse
from itertools import combinations
import random

import numpy as np
import torch
from lightgbm import Booster

from experiments.competition import save_grid
from src.data import get_instances, gold_indices, load_catalog
from src.evaluate import evaluate_ranking
from src.finetune import MODEL_DIR
from src.fusion import rank_by
from src.large_inputs import RUNS
from src.large_score import candidates
from src.stack import competitors, cross_fit, train_ranker
from src.train_reviews import evidence, simulation_records
from src.v2_matching import constrained
from src.v2_meta import labelled_views, VIEWS

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def describe(groups):
    return np.array(
        [
            [
                (
                    r["timestamp"] / 86400000,
                    np.log1p(r["helpful_vote"]),
                    r["rating"],
                    r["verified_purchase"],
                    np.log1p(len(r["text"] or "")),
                )
                for r in group
            ]
            for group in groups
        ],
        dtype=np.float64,
    )


def differences(q, d):
    distance = abs(q[:, :, None] - d[:, None, :])
    overlap = (q.min(1) <= d.max(1)) & (d.min(1) <= q.max(1))
    spread = q.std(1) + d.std(1)
    mean_gap = abs(q.mean(1) - d.mean(1))
    return np.hstack(
        [
            mean_gap,
            abs(q.std(1) - d.std(1)),
            spread,
            overlap,
            mean_gap / (spread + 0.1),
            distance.mean((1, 2)),
            distance.min((1, 2)),
            distance.max((1, 2)),
            distance.min(1).mean(1),
            distance.min(2).mean(1),
        ]
    ).astype(np.float32)


def train(smoke, augment, stem):
    train_set = get_instances("train")
    gold = gold_indices(train_set)
    assert set(gold).isdisjoint(gold_indices(get_instances("val")))
    queries, docs, mask = simulation_records(train_set, frac_known=1.0)
    assert mask.all() and len(docs) == 18000
    assert {id(r) for t in queries for r in t["reviews"]}.isdisjoint(
        id(r) for reviews in docs.values() for r in reviews
    )
    a = describe(t["reviews"] for t in queries)
    b = describe(docs[d] for d in gold)
    pool, _ = candidates("train")
    pos = np.full(50000, -1)
    pos[gold] = np.arange(len(gold))
    titles = [str(d.get("title") or "").lower().strip() for d in load_catalog()]
    rng = np.random.default_rng(42)
    groups = []
    for i, d in enumerate(gold[:800] if smoke else gold):
        hard = [pos[p] for p in pool[i] if pos[p] >= 0 and p != d and titles[p] != titles[d]][:9]
        while len(hard) < 9:
            j = int(rng.integers(len(gold)))
            if j != i and j not in hard and titles[gold[j]] != titles[d]:
                hard.append(j)
        groups.append([i, *hard])
    indices = np.array(groups)
    assert (np.diff(np.sort(indices, axis=1), axis=1) > 0).all()
    n = 600 if smoke else len(groups)
    hold = differences(
        np.repeat(a[len(groups) - 200 : len(groups)], 10, axis=0), b[indices[-200:].ravel()]
    )
    if augment:
        reviews = np.concatenate([a, b], axis=1)
        choices = list(combinations(range(5), 2))
        assert len(choices) == 10
    else:
        choices = [(3, 4)]
    parts = []
    for pair in choices:
        if augment:
            query = [j for j in range(5) if j not in pair]
            assert sorted([*query, *pair]) == list(range(5))
            a, b = reviews[:, query], reviews[:, pair]
        parts.append(differences(np.repeat(a[:n], 10, axis=0), b[indices[:n].ravel()]))
    x = np.concatenate(parts).reshape(n * len(choices), 10, -1)
    del parts
    y = np.zeros(x.shape[:2], dtype=np.int32)
    y[:, 0] = 1
    model = train_ranker(x, y, trees=30 if smoke else 100)
    pred = model.predict(hold, num_threads=4).reshape(200, 10)
    assert np.isfinite(pred).all()
    wins = (pred[:, 0] > pred[:, 1:].max(1)).mean()
    print(
        "groups",
        len(y),
        "features",
        x.shape[-1],
        "held" if smoke else "fit",
        "top1",
        wins,
        flush=True,
    )
    if smoke:
        assert wins > 0.1
        return
    path = MODEL_DIR / f"{stem}.txt"
    if path.exists():
        raise FileExistsError(path)
    model.save_model(str(path))
    model = Booster(model_file=str(path))
    np.testing.assert_array_equal(pred.ravel(), model.predict(hold, num_threads=4))
    return model


def score(model, split, stem):
    idx, qid = candidates(split)
    records, docs = evidence(split)
    np.testing.assert_array_equal(qid, [t["query_id"] for t in records])
    rows = np.array(sorted(docs))
    a, b = describe(t["reviews"] for t in records), describe(docs[d] for d in rows)
    if split == "test":
        # Match the trained 3-vs-2 sizes. Shuffle each set independently before pairing subsets.
        assert a.shape[1] == b.shape[1] == 5
        rng = np.random.default_rng(42)
        for data in (a, b):
            order = rng.random(data.shape[:2]).argsort(1)
            data[:] = np.take_along_axis(data, order[..., None], axis=1)
        pairs = list(combinations(range(5), 2))
        subsets = [([k for k in range(5) if k not in pair], list(pair)) for pair in pairs]
        assert len({tuple(q) for q, _ in subsets}) == len(subsets) == 10
    else:
        assert (a.shape[1], b.shape[1]) == (3, 2)
        subsets = [([0, 1, 2], [0, 1])]
    i, j = np.nonzero(np.isin(idx, rows))
    k = np.searchsorted(rows, idx[i, j])
    assert np.array_equal(rows[k], idx[i, j])
    values = np.full(idx.shape, np.nan, np.float32)
    for start in range(0, len(k), 20000):
        s = slice(start, start + 20000)
        query, known = a[i[s]], b[k[s]]
        predictions = []
        for qs, ds in subsets:
            x = differences(query[:, qs], known[:, ds])
            predictions.append(model.predict(x, num_threads=4))
        values[i[s], j[s]] = np.mean(predictions, axis=0)
    assert np.isfinite(values).sum() == len(i)
    path = RUNS / f"{stem}_{split}.npz"
    if path.exists():
        with np.load(path) as saved:
            for key, data in (("qid", qid), ("idx", idx), ("scores", values)):
                np.testing.assert_array_equal(saved[key], data)
    else:
        np.savez(path, qid=qid, idx=idx, scores=values)
    print(
        split,
        "known pairs",
        len(i),
        "views",
        len(subsets),
        "mean/sd",
        values[i, j].mean(),
        values[i, j].std(),
        flush=True,
    )
    return idx, qid, values


def compare(encoders, stem):
    with np.load(RUNS / f"{stem}_sim.npz") as f:
        items, ids, values = f["idx"], f["qid"], f["scores"]
    idx, qid, x, y, _, _ = labelled_views(encoders)
    assert np.array_equal(idx[:, 1], items) and np.array_equal(ids, qid)
    feature = np.full(y.shape, np.nan, np.float32)
    feature[:, 1] = values
    records = get_instances("val")
    gold, group = gold_indices(records), simulation_records(records)[2]
    extra, baseline, rows = competitors("stage1_v2"), {}, []
    for name in ("matched", "evidence"):
        inputs = x if name == "matched" else np.concatenate([x, feature[..., None]], axis=-1)
        pred, fold = cross_fit(inputs, y)
        np.testing.assert_array_equal(np.bincount(fold), [400] * 5)
        for i, split in enumerate(VIEWS):
            p, peak = constrained(idx[:, i], pred[:, i], extra, 0.75, 1, 30)
            ranked = rank_by(idx[:, i], p)
            hit = (ranked[:, :10] == gold[:, None]).any(1)
            baseline.setdefault(split, hit)
            diff = hit.astype(int) - baseline[split].astype(int)
            rows.append(
                dict(
                    split=split,
                    variant=name,
                    **evaluate_ranking(ranked, gold, (10, 50, 100)),
                    known=hit[group].mean() if split == "sim" else "",
                    unknown=hit[~group].mean() if split == "sim" else "",
                    gained=int((diff > 0).sum()),
                    lost=int((diff < 0).sum()),
                    paired_se=diff.std(ddof=1) / np.sqrt(len(diff)),
                    peak=peak,
                )
            )
            print(name, split, hit.mean(), flush=True)
    suffix = "" if len(encoders) == 1 else "_" + "_".join(encoders).lower()
    save_grid(stem + suffix, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--test", action="store_true")
    group.add_argument("--compare", nargs="+", choices=("E4", "E5-warm"))
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    stem = "e8_augmented" if args.augment else "e8_evidence"
    if args.test:
        learner = Booster(model_file=str(MODEL_DIR / f"{stem}.txt"))
        assert learner.num_feature() == 50
        score(learner, "sim", stem)
        score(learner, "test", stem)
    elif args.compare:
        compare(["BERT", *args.compare], stem)
    else:
        learner = train(args.smoke, args.augment, stem)
        if not args.smoke:
            score(learner, "sim", stem)
            compare(["BERT"], stem)
