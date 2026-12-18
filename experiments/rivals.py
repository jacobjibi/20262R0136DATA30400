"""E6b. Assess retrieval competition and review agreement features by query fold."""
import argparse
import time
import random
import numpy as np
import torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.features import RUNS, column_features, review_agreement
from src.fusion import rank_by, zrows
from src.stack import competitors, cross_fit, design
from src.train_reviews import simulation_split
from .competition import save_grid


def extra_features(split, stage):
    path = RUNS / f"{stage}_rivals_{split}.npz"
    idx = np.load(RUNS / f"{stage}_{split}.npz")["idx"][:, :100]
    if path.exists():
        with np.load(path) as f:
            assert np.array_equal(f["idx"], idx)
            return {k: f[k] for k in f.files if k != "idx"}
    start = time.perf_counter()
    extra = None if split == "test" else competitors(stage)[0]
    fields = ["meta", "title", "features", "C5", "C6"]
    if stage == "stage1_v2":
        fields.append("C8")
    features = column_features(idx, split, extra, fields)
    print("rivals", time.perf_counter() - start)
    features.update(review_agreement(split, idx))
    np.savez(path, idx=idx, **{k: v.astype(np.float32) for k, v in features.items()})
    print("with agreement", time.perf_counter() - start)
    return features


def measure(split):
    start = time.perf_counter()
    gold = gold_indices(get_instances("val"))
    mask = simulation_split(get_instances("val"))[2]
    idx, x, _ = design(split, "stage1", ["E3b"])
    extra = extra_features(split, "stage1")
    rows = []
    y = (idx == gold[:, None]).astype(np.int32)
    for variant, add in [("rivals", [k for k in extra if not k.startswith("known_")]),
                         ("agreement", list(extra))]:
        if split == "val" and variant == "agreement":
            continue
        tic = time.perf_counter()
        columns = list(x) + add
        X = np.stack([x[k] for k in x] + [extra[k] for k in add], axis=-1, dtype=np.float32)
        oof, fold = cross_fit(X, y)
        np.savez(RUNS / f"E6b_{variant}_{split}.npz", idx=idx, scores=oof, fold=fold, columns=columns)
        for w in (0, 0.25, 0.5, 0.75, 1):
            ranked = rank_by(idx, (1-w)*zrows(oof) + w*zrows(x["corrected"]))
            hits = (ranked[:, :10] == gold[:, None]).any(axis=1)
            row = dict(split=split, variant=variant, w=w, **evaluate_ranking(ranked, gold, (10,50,100)),
                       known=hits[mask].mean() if split=="sim" else "",
                       unknown=hits[~mask].mean() if split=="sim" else "", seconds=time.perf_counter()-tic)
            rows.append(row)
            print(row)
    save_grid("E6b_"+split, rows)
    print("seconds", time.perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["features", "measure"])
    parser.add_argument("split", choices=["val", "sim", "test"])
    cfg = parser.parse_args()
    if cfg.task == "features":
        extra_features(cfg.split, "stage1")
    else:
        measure(cfg.split)
