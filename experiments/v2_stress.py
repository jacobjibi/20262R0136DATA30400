"""Replace in-sample competitors with unseen queries that may share a product."""

import argparse
import random

import numpy as np
import torch

from experiments.competition import save_grid
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import rank_by
from src.large_inputs import RUNS
from src.stack import folds, train_ranker
from src.train_reviews import simulation_records
from src.v2_matching import constrained
from src.v2_meta import labelled_views, rival_bank, VIEWS

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def stress(tag, encoders):
    idx, qid, x, y, columns, cut = labelled_views(encoders)
    ids, queries, alt, label, names, n = labelled_views(encoders, blind=True)
    assert np.array_equal(idx, ids) and np.array_equal(qid, queries)
    assert np.array_equal(y, label) and columns == names and n == cut
    np.testing.assert_array_equal(x[..., :cut], alt[..., :cut])
    cache = []
    for split in VIEWS:
        with np.load(RUNS / f"{tag}_{split}.npz") as f:
            assert np.array_equal(qid, f["qid"])
            cache.append(f["joint"])
    reference = np.stack(cache, axis=1)
    original, shifted, refitted = [np.full_like(reference, np.nan) for _ in range(3)]
    for number, (tr, va) in enumerate(folds(len(idx))):
        assert not np.intersect1d(tr, va).size
        for inputs, output in ((x, shifted), (alt, refitted)):
            model = train_ranker(inputs[tr].reshape(-1, 100, len(columns)), y[tr].reshape(-1, 100))
            if inputs is x:
                replay = model.predict(x[va].reshape(-1, len(columns)), num_threads=4)
                original[va] = replay.reshape(-1, 2, 100)
                if number == 0:
                    check = train_ranker(
                        x[tr].reshape(-1, 100, len(columns)), y[tr].reshape(-1, 100)
                    )
                    repeat = check.predict(x[va].reshape(-1, len(columns)), num_threads=4)
                    np.testing.assert_array_equal(replay, repeat)
                print(
                    "max absolute change from saved fit",
                    abs(replay - reference[va].ravel()).max(),
                    flush=True,
                )
            output[va] = model.predict(alt[va].reshape(-1, len(columns)), num_threads=4).reshape(
                -1, 2, 100
            )
        print("verified paired fold", number, flush=True)

    gold = gold_indices(get_instances("val"))
    mask = simulation_records(get_instances("val"))[2]
    rows = []
    # Isolate a population change by predicting both views with the very same boosters.
    for variant, values in (
        ("saved", reference),
        ("original", original),
        ("shifted", shifted),
        ("refitted", refitted),
    ):
        bank = rival_bank(variant in ("shifted", "refitted"))
        extra = (bank["idx"], bank["scores"])
        assert np.isfinite(values).all()
        for i, split in enumerate(VIEWS):
            for t in (None, 0.5, 0.75, 1, 1.25):
                pred, peak = values[:, i], ""
                if t is not None:
                    pred, peak = constrained(idx[:, i], pred, extra, t, 1, 30)
                ranked = rank_by(idx[:, i], pred)
                hit = (ranked[:, :10] == gold[:, None]).any(1)
                rows.append(
                    dict(
                        split=split,
                        variant=variant,
                        T=t or "",
                        max_mass=peak,
                        **evaluate_ranking(ranked, gold, (10, 50, 100)),
                        known=hit[mask].mean() if split == "sim" else "",
                        unknown=hit[~mask].mean() if split == "sim" else "",
                    )
                )
    save_grid(tag + "_stress", rows)
    for row in rows:
        if row["T"] in ("", 0.75):
            print(row["split"], row["variant"], row["T"], row["R@10"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("encoders", nargs="+", choices=("BERT", "E4", "E5-warm"))
    args = parser.parse_args()
    stress(args.tag, args.encoders)
