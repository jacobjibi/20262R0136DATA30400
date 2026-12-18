"""E6. Keep every candidate of a query together through training and evaluation."""
import numpy as np
from lightgbm import LGBMRanker
from sklearn.model_selection import KFold

from .features import RUNS, competition, relative
from .fusion import fuse_scores
from .retrieval import matrix


def competitors(stage):
    path = "A4c_raw_train" if stage == "stage1" else "stage1_v2_train"
    with np.load(RUNS / f"{path}.npz") as f:
        return f["idx"][:, :100], f["scores"][:, :100]


def design(split, stage, encoders):
    with np.load(RUNS / f"{stage}_{split}.npz") as f:
        idx, s = f["idx"][:, :100], f["scores"][:, :100]
    x = {}
    relative(x, "stage", s)
    for name in ("C5", "C6") if stage == "stage1" else ("C5", "C6", "C8"):
        relative(x, name, np.take_along_axis(matrix(split, name), idx, 1))
    for name in encoders:
        with np.load(RUNS / f"{name}_{split}.npz") as f:
            assert np.array_equal(f["idx"], idx), name
            relative(x, name, f["ce"])
    families = {"scores": list(x)}
    with np.load(RUNS / f"{stage}_features_{split}.npz") as f:
        assert np.array_equal(f["idx"], idx)
        x.update({name: f[name] for name in f.files if name != "idx"})
    families["D1"] = ["category"]
    families["A4"] = [k for k in x if k not in families["scores"] and k != "category"]
    extra = None if split == "test" else competitors(stage)
    fusion = fuse_scores(s, x[encoders[0]], 0.5) if encoders else s
    global_scores = competition(idx, fusion, extra)
    families["F3"] = list(global_scores)
    x.update(global_scores)
    return idx, x, families


def query_softmax(y_true, y_pred, weight, group):
    """Gradient and Hessian diagonal of query cross-entropy, ignoring rows without gold."""
    assert weight is None and np.all(group == group[0])
    labels = y_true.reshape(len(group), -1)
    scores = y_pred.reshape(labels.shape)
    p = np.exp(scores - scores.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    mass = labels.sum(1, keepdims=True)
    return (mass * p - labels).ravel(), (mass * p * (1 - p)).ravel()


def train_ranker(x, y, trees=100, *, leaves=15, truncation=13, objective="lambdarank"):
    n, k, f = x.shape
    assert objective in ("lambdarank", "rank_xendcg", "softmax")
    options = (dict(lambdarank_truncation_level=truncation, label_gain=[0, 1])
               if objective == "lambdarank" else {})
    if objective == "rank_xendcg":
        options["objective_seed"] = 42
    model = LGBMRanker(objective=query_softmax if objective == "softmax" else objective,
                       n_estimators=trees, num_leaves=leaves, min_child_samples=40,
                       learning_rate=0.05, reg_lambda=2, **options,
                       random_state=42, deterministic=True, force_col_wise=True,
                       n_jobs=4, verbosity=-1)
    model.fit(x.reshape(n*k, f), y.ravel(), group=[k]*n, eval_at=(10,))
    return model.booster_


def folds(n):
    return KFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(n))


def cross_fit(x, y, trees=100, *, objective="lambdarank"):
    # Optional second axis holds multiple views of a query. Split IDs before flattening it.
    assert x.shape[:-1] == y.shape and x.ndim in (3, 4)
    k, f = x.shape[-2:]
    out = np.full(y.shape, np.nan, np.float64)
    fold_ids = np.full(len(y), -1, np.int32)
    for fold, (tr, va) in enumerate(folds(len(y))):
        assert not np.intersect1d(tr, va).size and (fold_ids[va] == -1).all()
        model = train_ranker(x[tr].reshape(-1, k, f), y[tr].reshape(-1, k), trees,
                             objective=objective)
        out[va] = model.predict(x[va].reshape(-1, f), num_threads=4).reshape(y[va].shape)
        fold_ids[va] = fold
    assert np.isfinite(out).all() and (fold_ids >= 0).all()
    return out, fold_ids
