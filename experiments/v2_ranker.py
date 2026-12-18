"""Vary LambdaMART capacity and the truncation point on paired, fixed query folds."""

import argparse
import random

import numpy as np
import torch

from experiments.competition import save_grid
from experiments.v2_distill import paired_predictions
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import rank_by, zrows
from src.stack import competitors, cross_fit, folds, query_softmax, train_ranker
from src.train_reviews import simulation_records
from src.v2_adapter import add_adapter
from src.v2_matching import constrained
from src.v2_meta import labelled_views, VIEWS

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def check_objectives():
    group = np.array([3, 3])
    y = np.array([0, 1, 0, 0, 0, 0])
    logits = np.array([0.0, -0.5, 0.3, 0.4, -0.2, 0.7])
    grad, hess = query_softmax(y, logits, None, group)

    def loss(s):
        return np.log(np.exp(s[:3]).sum()) - s[1]

    for i, step in enumerate(np.eye(6) * 1e-4):
        hi, lo = loss(logits + step), loss(logits - step)
        np.testing.assert_allclose(grad[i], (hi - lo) / 2e-4, atol=1e-8)
        np.testing.assert_allclose(hess[i], (hi + lo - 2 * loss(logits)) / 1e-8, atol=1e-6)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(300, 10, 3))
    y = (x[..., 1] == x[..., 1].max(1, keepdims=True)).astype(np.int32)
    for objective in ("lambdarank", "rank_xendcg", "softmax"):
        model = train_ranker(x[:250], y[:250], 12, objective=objective)
        s = model.predict(x[250:].reshape(-1, 3), num_threads=4).reshape(-1, 10)
        hit = (s.argmax(1) == y[250:].argmax(1)).mean()
        assert np.isfinite(s).all() and hit > 0.5
        print(objective, "synthetic held-out top1", hit, flush=True)


def objectives(tag, encoders, adapter):
    idx, qid, x, y, columns, cut = labelled_views(encoders)
    x, _, _ = add_adapter(adapter, idx, qid, x, columns, cut)
    count = x.shape[-1]

    def predictions():
        models = {}
        for key in ("lambdarank", "rank_xendcg", "softmax"):
            out, fold = cross_fit(x, y, objective=key)
            np.testing.assert_array_equal(np.bincount(fold), [400] * 5)
            models[key] = zrows(out.reshape(-1, 100)).reshape(out.shape)
            yield "matched" if key == "lambdarank" else key, out, count
        for key in ("rank_xendcg", "softmax"):
            yield "mean-" + key, (models["lambdarank"] + models[key]) / 2, count
        yield "mean-all", np.mean(list(models.values()), axis=0), count

    save_grid(tag + "_objectives", paired_predictions(idx, predictions()))


def compare(tag, encoders):
    idx, _, x, y, columns, _ = labelled_views(encoders)
    n = len(columns)
    val = get_instances("val")
    gold, mask = gold_indices(val), simulation_records(val)[2]
    configs = ((15, 13), (7, 13), (31, 13), (15, 5), (15, 30))
    rounds = (100, 60, 180)
    outputs = {}
    for leaves, truncation in configs:
        name = f"L{leaves}-K{truncation}"
        for count in rounds:
            outputs[name, count] = np.full(y.shape, np.nan)
        for train, held in folds(len(idx)):
            assert not np.intersect1d(train, held).size and len(held) == 400
            booster = train_ranker(
                x[train].reshape(-1, 100, n),
                y[train].reshape(-1, 100),
                max(rounds),
                leaves=leaves,
                truncation=truncation,
            )
            for count in rounds:
                pred = booster.predict(x[held].reshape(-1, n), num_iteration=count, num_threads=4)
                outputs[name, count][held] = pred.reshape(y[held].shape)
        print("fitted", name, flush=True)
    for count in rounds:
        values = [zrows(v.reshape(-1, 100)) for (_, k), v in outputs.items() if k == count]
        assert len(values) == len(configs)
        outputs["mean-z", count] = np.mean(values, axis=0).reshape(y.shape)
    rows = []
    baseline = {}
    extra = competitors("stage1_v2")
    for (name, count), scores in outputs.items():
        assert np.isfinite(scores).all()
        for i, split in enumerate(VIEWS):
            p, peak = constrained(idx[:, i], scores[:, i], extra, 0.75, 1, 30)
            rank = rank_by(idx[:, i], p)
            hit = (rank[:, :10] == gold[:, None]).any(1)
            if name == "L15-K13" and count == 100:
                baseline[split] = hit
            delta = hit.astype(int) - baseline[split].astype(int)
            rows.append(
                dict(
                    split=split,
                    variant=name,
                    trees=count,
                    **evaluate_ranking(rank, gold, (10, 50, 100)),
                    known=hit[mask].mean() if split == "sim" else "",
                    unknown=hit[~mask].mean() if split == "sim" else "",
                    gained=int((delta == 1).sum()),
                    lost=int((delta == -1).sum()),
                    paired_se=delta.std(ddof=1) / np.sqrt(len(delta)),
                    max_mass=peak,
                )
            )
    save_grid(tag + "_ranker", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("encoders", nargs="+", choices=("BERT", "E4", "E5-warm"))
    parser.add_argument("--objectives", action="store_true")
    parser.add_argument("--adapter", choices=("control", "blind"), default="")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_objectives()
    elif args.objectives:
        objectives(args.tag, args.encoders, args.adapter)
    else:
        compare(args.tag, args.encoders)
