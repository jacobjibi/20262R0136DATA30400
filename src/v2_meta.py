"""E6 features and query-grouped ranking for a fixed 100-candidate pool."""

import numpy as np

from .data import clean_text, get_instances, gold_indices, load_catalog, query_text
from .features import (
    competition,
    known_consistency,
    normalized,
    overlaps,
    relative,
    review_agreement,
    rival_stats,
)
from .fusion import zrows
from .large_inputs import RUNS, TAGS
from .large_score import candidates
from .stack import cross_fit, train_ranker
from .train_reviews import evidence
from .v2_adapter import add_adapter
from .v2_matching import bethe


def auxiliary(split):
    idx, qid = candidates(split)
    path = RUNS / f"stage1_v2_extra_{split}.npz"
    if path.exists():
        with np.load(path) as old:
            assert np.array_equal(old["qid"], qid) and np.array_equal(old["idx"], idx)
        return
    records, known = evidence(split)
    x = overlaps([query_text(t) for t in records], records, idx)
    # No brand field. Require the store name to be the leading phrase of the title.
    branded = np.array(
        [
            bool(c.get("store"))
            and normalized(clean_text(c.get("title"))).startswith(
                normalized(clean_text(c["store"]))
            )
            for c in load_catalog()
        ]
    )
    x["brand_exact"] = np.where(branded[idx], x["store_exact"], np.nan)
    x.update(known_consistency(records, known, idx))
    x.update(review_agreement(split, idx))
    x["has_known"] = np.isin(idx, list(known)).astype(np.float32)
    assert all(v.shape == idx.shape and not np.isinf(v).any() for v in x.values())
    np.savez(path, idx=idx, qid=qid, **x)
    print(split, "auxiliary", len(x), idx.shape, flush=True)


def scores(split, encoders):
    idx, qid = candidates(split)
    with np.load(RUNS / f"stage1_v2_{split}.npz") as f:
        x = {k: f[k] for k in f.files if k not in ("idx", "qid", "selection")}
    for name in encoders:
        with np.load(RUNS / f"{TAGS[name]}_{split}.npz") as ce:
            assert np.array_equal(idx, ce["idx"]) and np.array_equal(qid, ce["qid"])
            x[name] = ce["ce"]
            assert x[name].shape == idx.shape and np.isfinite(x[name]).all()
    return idx, qid, x


def base_fusion(x, encoders):
    return zrows(x["scores"]) + sum(zrows(x[k]) for k in encoders) / len(encoders)


def design(split, encoders, blind=False):
    idx, qid, x = scores(split, encoders)
    for kind in ("extra", "reviews_C8", "reviews_BM25"):
        with np.load(RUNS / f"stage1_v2_{kind}_{split}.npz") as f:
            assert np.array_equal(f["idx"], idx) and np.array_equal(f["qid"], qid)
            x.update({k: f[k] for k in f.files if k not in ("idx", "qid")})
    for key in ("scores", "C5", "C6", "C8", *encoders):
        relative(x, key, x[key])
        p = x[key + "_prob"]
        x[key + "_entropy"] = np.broadcast_to(-(p * np.log(p)).sum(1, keepdims=True), idx.shape)
    extra = None
    other = {}
    fields = ("meta", "title", "features", "C5", "C6", "C8")
    if split != "test":
        bank = rival_bank(blind, fields)
        extra = (bank["idx"], bank["scores"])
        other = bank

    def signals():
        for key in fields:
            yield key, x[key] if extra is None else np.vstack([x[key], other[key]])

    rival = rival_stats(idx, extra[0] if extra else None, signals())
    fused = base_fusion(x, encoders)
    rival.update(competition(idx, fused, extra))
    seen = list(evidence(split)[1])
    for beta in (0.5, 1, 2):
        _, odds, others, diag = bethe(idx, fused, extra, beta, seen, 2 if seen else 1)
        rival[f"bp_{beta}_log_odds"] = odds
        rival[f"bp_{beta}_claim_by_others"] = others
        print(split, "BP features", beta, diag, flush=True)
    columns = sorted(x) + sorted(rival)
    x.update(rival)
    assert len(set(columns)) == len(columns)
    X = np.stack([x[k] for k in columns], axis=-1, dtype=np.float32)
    assert not np.isinf(X).any()
    return idx, qid, X, columns, len(columns) - len(rival)


VIEWS = ("val", "sim")


def rival_bank(blind, fields=()):
    split = "blind" if blind else "train"
    with np.load(RUNS / f"stage1_v2_{split}.npz") as f:
        rows = slice(None)
        if blind:
            assert np.array_equal(f["qid"], [r["query_id"] for r in get_instances("test")])
            rows = np.random.default_rng(42).choice(len(f["qid"]), 18000, replace=False)
            assert not f["known"].any() and np.isnan(f["review_cos_z"]).all()
        bank = {key: f[key][rows] for key in ("idx", "scores", *fields)}
        assert bank["idx"].shape == (18000, 100)
        return bank


def labelled_views(encoders, blind=False):
    a, b = [design(split, encoders, blind) for split in VIEWS]
    assert np.array_equal(a[1], b[1]) and a[3:] == b[3:]
    idx = np.stack([a[0], b[0]], axis=1)
    x = np.stack([a[2], b[2]], axis=1)
    y = (idx == gold_indices(get_instances("val"))[:, None, None]).astype(np.int32)
    assert (y.sum(-1) <= 1).all()
    return idx, a[1], x, y, a[3], a[4]


def fit_oof(encoders, tag, adapter=""):
    idx, qid, x, y, columns, cut = labelled_views(encoders)
    x, columns, cut = add_adapter(adapter, idx, qid, x, columns, cut)
    joint, fold = cross_fit(x, y)
    assert np.array_equal(np.bincount(fold), [400] * 5)
    no_bp = np.array([not k.startswith("bp_") for k in columns])
    core = no_bp & np.array([not k.startswith(("BM25_review_", "C8_review_")) for k in columns])
    reference, folds1 = cross_fit(x[..., core], y)
    reviews, folds2 = cross_fit(x[..., no_bp], y)
    assert np.array_equal(fold, folds1) and np.array_equal(fold, folds2)
    for i, split in enumerate(VIEWS):
        raw, fold1 = cross_fit(x[:, i, :, :cut], y[:, i])
        rivals, fold2 = cross_fit(x[:, i], y[:, i])
        assert np.array_equal(fold, fold1) and np.array_equal(fold, fold2)
        np.savez(
            RUNS / f"{tag}_{split}.npz",
            idx=idx[:, i],
            qid=qid,
            raw=raw,
            rivals=rivals,
            joint=joint[:, i],
            core=reference[:, i],
            reviews=reviews[:, i],
            fold=fold,
            columns=columns,
            adapter=adapter,
        )
        print(split, "fold sizes", np.bincount(fold), "features", cut, len(columns), flush=True)


def predict(encoders, tag, adapter=""):
    from lightgbm import Booster

    from .finetune import MODEL_DIR

    if set(encoders) - {"BERT", "E5-warm"}:
        raise ValueError("Only metadata pair encoders can feed test predictions")

    idx, qid, x, columns, cut = design("test", encoders)
    x, columns, cut = add_adapter(adapter, idx, qid, x, columns, cut)
    ids, queries, xt, y, names, n = labelled_views(encoders)
    xt, names, n = add_adapter(adapter, ids, queries, xt, names, n)
    assert names == columns and n == cut
    if adapter:
        for split in VIEWS:
            with np.load(RUNS / f"{tag}_{split}.npz") as f:
                np.testing.assert_array_equal(f["columns"], columns)
                assert f["adapter"] == adapter
    predictions = {}
    for i, split in enumerate((*VIEWS, "joint")):
        if split == "joint":
            booster = train_ranker(
                xt.reshape(-1, idx.shape[1], len(columns)), y.reshape(-1, idx.shape[1])
            )
        else:
            booster = train_ranker(xt[:, i], y[:, i])
        path = MODEL_DIR / f"{tag}_{split}.txt"
        booster.save_model(str(path))
        matrix = x.reshape(-1, len(columns))
        values = booster.predict(matrix, num_threads=4)
        restored = Booster(model_file=str(path))
        np.testing.assert_array_equal(values, restored.predict(matrix, num_threads=4))
        print(split, "verified model reload on", len(values), "test pairs", flush=True)
        assert np.isfinite(values).all()
        predictions[split] = values.reshape(idx.shape)
    np.savez(
        RUNS / f"{tag}_test.npz", idx=idx, qid=qid, columns=columns, adapter=adapter, **predictions
    )
