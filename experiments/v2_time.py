"""Audit transfer of review timing without using timestamps to select test pairs."""

import random

import numpy as np
import torch

from experiments.competition import save_grid
from src.data import gold_indices
from src.train_reviews import evidence
from src.v2_meta import scores

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def temporal_summary(a, b):
    a, b = a / 86400000, b / 86400000
    distance = abs(a[:, :, None] - b[:, None, :])
    earlier = a.max(1) < b.min(1)
    later = a.min(1) > b.max(1)
    summary = dict(
        overlap=(~earlier & ~later).mean(),
        all_before=earlier.mean(),
        all_after=later.mean(),
        identical_time=(distance.min((1, 2)) == 0).mean(),
    )
    for label, values in (
        ("nearest_days", distance.min(2).mean(1)),
        ("mean_days", distance.mean((1, 2))),
        ("farthest_days", distance.max((1, 2))),
        ("query_span", np.ptp(a, axis=1)),
        ("known_span", np.ptp(b, axis=1)),
    ):
        for p, v in zip((10, 50, 90), np.percentile(values, (10, 50, 90))):
            summary[f"{label}_p{p}"] = v
    return summary


def audit():
    rows = []
    rng = np.random.default_rng(42)
    for split in ("sim", "test"):
        records, known = evidence(split)
        idx, qid, x = scores(split, ["BERT"])
        assert np.array_equal(qid, [q["query_id"] for q in records])
        available = np.isin(idx, list(known))
        top = idx[:, 0]
        # S1v2, dense, BERT and known-review BM25 all agree on their first choice.
        match = available[:, 0] & (x["known"][:, 0] > 0)
        for key in ("C8", "BERT", "known"):
            match &= x[key].argmax(1) == 0
        selected = [("text_agreement", match, top)]
        if split == "sim":
            gold = gold_indices(records)
            wrong = available & (idx != gold[:, None])
            runner = idx[np.arange(len(idx)), wrong.argmax(1)]
            selected.extend(
                [
                    ("known_gold", np.isin(gold, list(known)), gold),
                    ("first_known_wrong", wrong.any(1), runner),
                ]
            )
        for name, keep, docs in selected:
            i = np.flatnonzero(keep)
            assert len(i) > 0
            a = np.array([[r["timestamp"] for r in records[j]["reviews"]] for j in i], np.float64)
            b = np.array([[r["timestamp"] for r in known[d]] for d in docs[i]], np.float64)
            groups = [(a, b)]
            if split == "test":

                def subset(t, k):
                    ids = np.argsort(rng.random(t.shape), axis=1)[:, :k]
                    return np.take_along_axis(t, ids, 1)

                groups.append((subset(a, 3), subset(b, 2)))
            for q, d in groups:
                row = dict(
                    split=split,
                    selection=name,
                    n=len(i),
                    query_count=q.shape[1],
                    known_count=d.shape[1],
                    precision=(docs[i] == gold[i]).mean() if split == "sim" else "",
                    **temporal_summary(q, d),
                )
                rows.append(row)
                print(
                    *(
                        row[k]
                        for k in (
                            "split",
                            "selection",
                            "n",
                            "query_count",
                            "known_count",
                            "precision",
                            "overlap",
                            "all_before",
                            "all_after",
                            "nearest_days_p50",
                        )
                    ),
                    flush=True,
                )
    save_grid("stage1_v2_time", rows)


if __name__ == "__main__":
    audit()
