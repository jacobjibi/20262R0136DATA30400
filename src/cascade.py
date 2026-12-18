"""Use expensive pair scores only for shortlisted products, retaining all 100 candidates."""

import numpy as np

from .features import relative
from .finetune import MODEL_DIR
from .final_pipeline import capped
from .fusion import softmax_rows, zrows
from .large_inputs import RUNS
from .large_score import score_stem, scoring_pool
from .stack import train_ranker
from .v2_adapter import add_adapter
from .train_reviews import evidence as review_bank
from .v2_matching import bethe, constrained
from .v2_meta import design, labelled_views, rival_bank, VIEWS

BASE = "e6_bertv2"
ENCODER = "E5-warm"
DEPTH = 60
NESTED = RUNS / "e6_bertv2_inner.npz"


def top_columns(scores, k):
    return np.argsort(-scores, axis=-1, kind="stable")[..., :k]


def take(matrix, columns):
    return np.take_along_axis(matrix, columns, axis=-1)


def status_scores(values, known, method):
    """Compare a product to other scored products with the same evidence availability."""
    assert values.shape == known.shape and known.dtype == bool
    assert method in ("raw", "center", "standardize") and np.isfinite(values).all()
    if method == "raw":
        return values
    result = np.empty_like(values, dtype=np.float64)
    for mask in (known, ~known):
        n = mask.sum(-1, keepdims=True).clip(min=1)
        mean = (values * mask).sum(-1, keepdims=True, dtype=np.float64) / n
        centered = values - mean
        if method == "standardize":
            variance = (centered**2 * mask).sum(-1, keepdims=True) / n
            centered /= np.sqrt(variance) + 1e-9
        result[mask] = centered[mask]
    return result


def read_scores(name, split, depth, expected):
    stem = score_stem(name, split, depth)
    idx, qid = scoring_pool(name, split, depth)
    with np.load(RUNS / f"{stem}.npz") as f:
        assert np.array_equal(f["idx"], idx) and np.array_equal(f["qid"], qid)
        values = f["ce"]
    assert values.shape == idx.shape and np.isfinite(values).all()
    if depth == 100:
        assert np.array_equal(expected, idx)
        return values
    with np.load(RUNS / f"{stem}_pool.npz") as pool:
        columns = pool["columns"]
    assert np.array_equal(take(expected, columns), idx)
    full = np.full(expected.shape, np.nan, np.float32)
    np.put_along_axis(full, columns, values, axis=1)
    assert np.isfinite(full).sum() == idx.size
    return full


def test_pool(depth=DEPTH):
    idx, qid, p, _ = capped(BASE, "test", 0.75)
    cols = top_columns(p, depth)
    path = RUNS / f"{score_stem(ENCODER, 'test', depth)}_pool.npz"
    if not path.exists():
        np.savez(path, columns=cols, idx=take(idx, cols), qid=qid)
    selected, _ = scoring_pool(ENCODER, "test", depth)
    np.testing.assert_array_equal(selected, take(idx, cols))
    print("verified test pool", ENCODER, selected.shape, selected.size, flush=True)


def predict_grouped(x, y, train, apply):
    k, d = x.shape[-2:]
    assert not np.intersect1d(train, apply).size
    ranker = train_ranker(x[train].reshape(-1, k, d), y[train].reshape(-1, k))
    return ranker.predict(x[apply].reshape(-1, d), num_threads=4).reshape(y[apply].shape)


def nested_gates():
    """Keep the outer evaluation fold and each inner target fold out of gate fitting."""
    idx, qid, x, y, columns, cut = labelled_views(["BERT"])
    joint, raw, folds = [], [], []
    for i, split in enumerate(VIEWS):
        with np.load(RUNS / f"{BASE}_{split}.npz") as f:
            assert np.array_equal(idx[:, i], f["idx"]) and np.array_equal(qid, f["qid"])
            assert np.array_equal(f["columns"], columns)
            joint.append(f["joint"])
            raw.append(f["raw"])
            folds.append(f["fold"])
    fold = folds[0]
    np.testing.assert_array_equal(fold, folds[1])
    np.testing.assert_array_equal(np.bincount(fold), [400] * 5)
    j = np.stack(joint, axis=1)
    r = np.stack(raw, axis=1)
    nested_j = np.full((5, *y.shape), np.nan)
    nested_r = np.full_like(nested_j, np.nan)
    for a in range(5):
        held = fold == a
        nested_j[a, held], nested_r[a, held] = j[held], r[held]
        for b in range(a + 1, 5):
            ids = np.flatnonzero((fold == a) | (fold == b))
            train = np.flatnonzero((fold != a) & (fold != b))
            assert len(train) == 1200 and len(ids) == 800
            jp = predict_grouped(x, y, train, ids)
            rp = np.stack(
                [predict_grouped(x[:, i, :, :cut], y[:, i], train, ids) for i in range(2)], axis=1
            )
            for outer, inner in ((a, b), (b, a)):
                pick = fold[ids] == inner
                nested_j[outer, ids[pick]] = jp[pick]
                nested_r[outer, ids[pick]] = rp[pick]
            print("excluded", a, b, flush=True)
    assert np.isfinite(nested_j).all() and np.isfinite(nested_r).all()
    bank = rival_bank(False)
    extra = bank["idx"], bank["scores"]
    for outer in range(5):
        for i in range(2):
            p, _ = constrained(idx[:, i], nested_j[outer, :, i], extra, 0.75, 1, 30)
            nested_j[outer, :, i] = np.log(p)
            nested_r[outer, :, i] = np.log(softmax_rows(nested_r[outer, :, i], 1.0))
    np.testing.assert_allclose(np.exp(nested_r).sum(-1), 1.0, atol=1e-10)
    np.testing.assert_allclose(np.exp(nested_j).sum(-1), 1.0, atol=1e-10)
    np.savez(NESTED, idx=idx, qid=qid, fold=fold, joint=nested_j, raw=nested_r)
    print("nested gates", nested_j.shape, flush=True)


def ce_fields(name, indices, logits, known=None):
    """Derive statistics inside the actual gate, leaving unscored slots missing."""
    scores = take(logits, indices)
    if known is not None:
        scores = status_scores(scores, take(known, indices), "standardize")
    assert np.isfinite(scores).all()
    fields = {}
    relative(fields, name, scores.reshape(-1, indices.shape[-1]))
    p = fields[name + "_prob"]
    fields[name + "_entropy"] = np.broadcast_to(-(p * np.log(p)).sum(1, keepdims=True), p.shape)
    for key, values in fields.items():
        arr = np.full(logits.shape, np.nan, np.float32)
        np.put_along_axis(arr, indices, values.reshape(indices.shape), axis=-1)
        fields[key] = arr
    return fields


def warm_fusion(stage, bert, cols, pair):
    """Replace half the BERT signal inside the shortlist, keeping the original tail."""
    fused = zrows(stage) + zrows(bert)
    adjustment = 0.5 * (zrows(take(pair, cols)) - zrows(take(bert, cols)))
    np.put_along_axis(fused, cols, take(fused, cols) + adjustment, axis=1)
    assert np.isfinite(fused).all()
    return fused


def warm_competition(idx, x, columns, cols, e5):
    test = idx.ndim == 2
    extra = None
    if not test:
        bank = rival_bank(False)
        extra = bank["idx"], bank["scores"]
    fields = {}
    for i, split in enumerate(("test",) if test else VIEWS):
        row = np.s_[:] if test else np.s_[:, i]
        stage = x[row][..., columns.index("scores")]
        bert = x[row][..., columns.index("BERT")]
        fused = warm_fusion(stage, bert, cols[row], e5[row])
        seen = list(review_bank(split)[1])
        for beta in (1, 2):
            _, odds, others, _ = bethe(idx[row], fused, extra, beta, seen, 2 if seen else 1)
            for key, values in (("log_odds", odds), ("claim_by_others", others)):
                fields.setdefault(f"warm_bp_{beta}_{key}", []).append(values)
    return {k: v[0] if test else np.stack(v, axis=1) for k, v in fields.items()}


def augment(x, prior, e5, idx=None, columns=None, depth=DEPTH):
    """Use only the eligible pair logits, retaining the original 100 candidates."""
    assert prior.shape == x.shape[:-1] == e5.shape and np.isfinite(prior).all()
    cols = top_columns(prior, depth)
    extra = {"gate_logp": prior, **ce_fields(ENCODER, cols, e5)}
    if idx is not None:
        extra.update(warm_competition(idx, x, columns, cols, e5))
    result = np.concatenate((x, np.stack(list(extra.values()), axis=-1, dtype=np.float32)), axis=-1)
    return result, list(extra)


def category_fields(idx, qid):
    results = []
    for i, split in enumerate(("test",) if idx.ndim == 2 else VIEWS):
        with np.load(RUNS / f"c8_category_{split}.npz") as f:
            np.testing.assert_array_equal(f["idx"], idx if idx.ndim == 2 else idx[:, i])
            np.testing.assert_array_equal(f["qid"], qid)
            results.append(np.stack([f["meta"], f["expanded"]], axis=-1))
    return results[0] if idx.ndim == 2 else np.stack(results, axis=1)


def additional(idx, qid, x, columns, cut, adapter, evidence):
    """Keep local features before the cut and cross-query features after it."""
    x, columns, cut = add_adapter(adapter, idx, qid, x, columns, cut)
    if evidence:
        test = idx.ndim == 2
        scores = np.full(idx.shape, np.nan, np.float32)
        split = "test" if test else "sim"
        with np.load(RUNS / f"e8_evidence_{split}.npz") as f:
            assert np.array_equal(f["qid"], qid) and np.array_equal(
                f["idx"], idx if test else idx[:, 1]
            )
            (scores if test else scores[:, 1])[:] = f["scores"]
        np.testing.assert_array_equal(
            np.isfinite(scores), x[..., columns.index("has_known")].astype(bool)
        )
        x = np.concatenate([x[..., :cut], scores[..., None], x[..., cut:]], axis=-1)
        columns = columns[:cut] + ["E8"] + columns[cut:]
        cut += 1
    assert len(set(columns)) == len(columns) == x.shape[-1]
    return x, columns, cut


def development_inputs(adapter, evidence):
    idx, qid, x, y, columns, cut = labelled_views(["BERT"])
    x, columns, cut = additional(idx, qid, x, columns, cut, adapter, evidence)
    e5 = np.stack(
        [read_scores(ENCODER, split, 100, idx[:, i]) for i, split in enumerate(VIEWS)], axis=1
    )
    return idx, qid, x, y, columns, cut, e5


def cascade_oof(tag, adapter="", evidence=False, warm_bp=False, depth=DEPTH):
    idx, qid, x, y, columns, cut, e5 = development_inputs(adapter, evidence)
    with np.load(NESTED) as f:
        assert np.array_equal(f["idx"], idx) and np.array_equal(qid, f["qid"])
        fold, joint, raw = f["fold"], f["joint"], f["raw"]
    joint_out, raw_out = np.full(y.shape, np.nan), np.full(y.shape, np.nan)
    for outer in range(5):
        tr, va = np.flatnonzero(fold != outer), np.flatnonzero(fold == outer)
        full, added = augment(x, joint[outer], e5, idx if warm_bp else None, columns, depth)
        joint_out[va] = predict_grouped(full, y, tr, va)
        del full
        local, _ = augment(x[..., :cut], raw[outer], e5, depth=depth)
        for i in range(2):
            raw_out[va, i] = predict_grouped(local[:, i], y[:, i], tr, va)
        del local
        print("cascade fold", outer, len(tr), len(va), flush=True)
    assert np.isfinite(joint_out).all() and np.isfinite(raw_out).all()
    for i, split in enumerate(VIEWS):
        np.savez(
            RUNS / f"{tag}_{split}.npz",
            idx=idx[:, i],
            qid=qid,
            fold=fold,
            joint=joint_out[:, i],
            raw=raw_out[:, i],
            columns=columns + added,
            e5_depth=depth,
            encoder=ENCODER,
            adapter=adapter,
            evidence=evidence,
            warm_bp=warm_bp,
        )


def cascade_predict(tag, adapter="", evidence=False, warm_bp=False, depth=DEPTH):
    from lightgbm import Booster

    idx, qid, x, y, columns, _, e5 = development_inputs(adapter, evidence)
    priors = []
    for i, split in enumerate(VIEWS):
        with np.load(RUNS / f"{tag}_{split}.npz") as f:
            assert np.array_equal(idx[:, i], f["idx"]) and np.array_equal(qid, f["qid"])
            assert int(f["e5_depth"]) == depth and f["encoder"] == ENCODER
            assert f["adapter"] == adapter and f["evidence"] == evidence
            assert f["warm_bp"] == warm_bp
            names = f["columns"]
        priors.append(np.log(capped(BASE, split, 0.75)[2]))
    full, added = augment(x, np.stack(priors, axis=1), e5, idx if warm_bp else None, columns, depth)
    assert np.array_equal(names, columns + added)
    booster = train_ranker(full.reshape(-1, 100, len(names)), y.reshape(-1, 100))
    path = MODEL_DIR / f"{tag}_joint.txt"
    booster.save_model(str(path))
    del full, x, e5
    idx, qid, x, fields, cut = design("test", ["BERT"])
    x, fields, _ = additional(idx, qid, x, fields, cut, adapter, evidence)
    assert fields == columns
    prior = np.log(capped(BASE, "test", 0.75)[2])
    e5 = read_scores(ENCODER, "test", depth, idx)
    full, added = augment(x, prior, e5, idx if warm_bp else None, fields, depth)
    assert np.array_equal(names, fields + added)
    matrix = full.reshape(-1, len(names))
    scores = booster.predict(matrix, num_threads=4)
    np.testing.assert_array_equal(
        scores, Booster(model_file=str(path)).predict(matrix, num_threads=4)
    )
    assert np.isfinite(scores).all()
    print("verified model reload on", len(scores), "test pairs", flush=True)
    np.savez(
        RUNS / f"{tag}_test.npz",
        idx=idx,
        qid=qid,
        joint=scores.reshape(idx.shape),
        columns=names,
        e5_depth=depth,
        encoder=ENCODER,
        adapter=adapter,
        evidence=evidence,
        warm_bp=warm_bp,
    )
