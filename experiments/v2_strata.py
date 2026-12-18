"""Measure and remove score shifts caused by the presence of review evidence."""

import argparse
import random

import numpy as np
import torch

from experiments.competition import save_grid
from src.cascade import (
    BASE,
    NESTED,
    ce_fields,
    predict_grouped,
    read_scores,
    status_scores,
    top_columns,
)
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import rank_by, zrows
from src.large_inputs import RUNS
from src.stack import competitors
from src.train_reviews import evidence, simulation_records
from src.v2_matching import bethe, constrained
from src.v2_meta import labelled_views, scores, VIEWS

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def compare(name):
    records = get_instances("val")
    gold, group = gold_indices(records), simulation_records(records)[2]
    extra = competitors("stage1_v2")
    rows = []
    for split in VIEWS:
        idx, qid, x = scores(split, [name])
        items = list(evidence(split)[1])
        known = np.isin(idx, items)
        target = idx == gold[:, None]
        if split == "sim":
            np.testing.assert_array_equal((known & target).any(1), group & target.any(1))
        else:
            assert not known.any()
        with np.load(RUNS / f"{BASE}_{split}.npz") as f:
            assert np.array_equal(f["idx"], idx) and np.array_equal(f["qid"], qid)
            prior = zrows(f["joint"])
        for label, mask in (("known", known), ("unknown", ~known)):
            if mask.any():
                negatives = x[name][mask & ~target]
                print(
                    split,
                    label,
                    "n",
                    len(negatives),
                    "negative mean/sd",
                    negatives.mean(),
                    negatives.std(),
                    "gold mean",
                    x[name][mask & target].mean(),
                    flush=True,
                )
        for method in ("raw", "center", "standardize"):
            ce = status_scores(x[name], known, method)
            if method != "raw":
                shifted = status_scores(x[name].astype(float) + 5 * known, known, method)
                np.testing.assert_allclose(ce, shifted, atol=1e-7)
            if split == "val":
                np.testing.assert_allclose(zrows(ce), zrows(x[name]), atol=1e-6)
            for weight in (None, 0, 0.125, 0.25, 0.5, 1):
                values, peak = ce, ""
                if weight is not None:
                    values, peak = constrained(idx, prior + weight * zrows(ce), extra, 0.75, 1, 30)
                rank = rank_by(idx, values)
                hit = (rank[:, :10] == gold[:, None]).any(1)
                rows.append(
                    dict(
                        split=split,
                        variant=method,
                        weight="" if weight is None else weight,
                        population=2000 if weight is None else 20000,
                        **evaluate_ranking(rank, gold, (10, 50, 100)),
                        known=hit[group].mean() if split == "sim" else "",
                        unknown=hit[~group].mean() if split == "sim" else "",
                        known_top10=np.isin(rank[:, :10], items).mean(),
                        peak=peak,
                    )
                )
    save_grid(name.lower() + "_strata", rows)


def nested(name):
    """Matched top-60 study. An outer label cannot determine a training-row gate."""
    idx, qid, x, y, columns, _ = labelled_views(["BERT"])
    known = x[..., columns.index("has_known")].astype(bool)
    seen = [list(evidence(split)[1]) for split in VIEWS]
    with np.load(NESTED) as f:
        assert np.array_equal(idx, f["idx"]) and np.array_equal(qid, f["qid"])
        fold, prior = f["fold"], f["joint"]
    ce = np.stack([read_scores(name, s, 100, idx[:, i]) for i, s in enumerate(VIEWS)], axis=1)
    extra = competitors("stage1_v2")
    outputs = {
        k: np.full_like(y, np.nan, dtype=float) for k in ("gate", "raw", "standardize", "claims")
    }
    for outer in range(5):
        tr, va = np.flatnonzero(fold != outer), np.flatnonzero(fold == outer)
        assert len(tr) == 1600 and len(va) == 400
        gate = prior[outer]
        selected = top_columns(gate, 60)
        for variant, output in outputs.items():
            fields = {"gate_logp": gate}
            if variant != "gate":
                group = None if variant == "raw" else known
                fields.update(ce_fields(name, selected, ce, group))
            if variant == "claims":
                odds, rival = np.empty_like(gate), np.empty_like(gate)
                for i, items in enumerate(seen):
                    blend = zrows(gate[:, i]) + 0.5 * np.nan_to_num(fields[name + "_z"][:, i])
                    _, odds[:, i], rival[:, i], _ = bethe(
                        idx[:, i], blend, extra, 2, items, 2 if items else 1
                    )
                fields.update(odds=odds, rival=rival)
            full = np.concatenate(
                [x, np.stack(list(fields.values()), axis=-1, dtype=np.float32)], axis=-1
            )
            output[va] = predict_grouped(full, y, tr, va)
            del full
        print("held fold", outer, flush=True)
    records = get_instances("val")
    gold, group = gold_indices(records), simulation_records(records)[2]
    rows, reference = [], {}
    for key, logits in outputs.items():
        assert np.isfinite(logits).all()
        for i, split in enumerate(VIEWS):
            p, peak = constrained(idx[:, i], logits[:, i], extra, 0.75, 1, 30)
            rank = rank_by(idx[:, i], p)
            hit = (rank[:, :10] == gold[:, None]).any(1)
            reference.setdefault(split, hit)
            diff = hit.astype(int) - reference[split].astype(int)
            rows.append(
                dict(
                    split=split,
                    variant=key,
                    **evaluate_ranking(rank, gold, (10, 50, 100)),
                    known=hit[group].mean() if split == "sim" else "",
                    unknown=hit[~group].mean() if split == "sim" else "",
                    gained=int((diff > 0).sum()),
                    lost=int((diff < 0).sum()),
                    paired_se=diff.std(ddof=1) / np.sqrt(len(diff)),
                    peak=peak,
                )
            )
            print(key, split, hit.mean(), flush=True)
    save_grid(name.lower() + "_nested", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("E4", "E5-warm"))
    parser.add_argument("--nested", action="store_true")
    args = parser.parse_args()
    (nested if args.nested else compare)(args.name)
