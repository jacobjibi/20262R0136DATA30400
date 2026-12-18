"""Catalog-wide C8 hybrid retrieval and refinement on the best 500 products per query."""

from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from . import retrieval
from .data import get_instances, gold_indices, query_text
from .dense import EMB_DIR, normalize, zscore
from .features import character_scores
from .finetune import MODEL_DIR
from .fusion import zrows
from .large_inputs import RUNS, TAGS
from .lexical import topk
from .taxonomy import agreement
from .train_reviews import evidence


def category(split, idx):
    with np.load(RUNS / "D1.npz") as post:
        if split == "train":
            state = torch.load(MODEL_DIR / "D1.pt", map_location="cpu", weights_only=True)
            x = torch.from_numpy(retrieval.embedding("C6", "train_queries"))
            q = F.normalize((x - state["center"]) @ state["instance.weight"].T)
            leaves = F.normalize(state["leaves"] @ state["label.weight"].T)
            prob = (20 * q @ leaves.T).softmax(1).numpy()
        else:
            prob = post[split + "_queries"]
        return agreement(prob, post["products"], idx)


def c8_emb(key):
    with np.load(EMB_DIR / f"{TAGS['C8']}_{key}.npz") as f:
        return normalize(f["emb"])


def broad(split):
    """Keep 500 rows of scores per query on disk. Discard full catalog matrices after gathering."""
    blind = split == "blind"
    view = "test" if blind else split
    records, known = (get_instances(view), {}) if blind else evidence(view)
    qid = np.array([t["query_id"] for t in records])
    q = c8_emb(view + "_queries")
    docs = c8_emb("products").T
    if known:
        with np.load(EMB_DIR / f"{TAGS['C8']}_{split}_known.npz") as f:
            rows, held = f["rows"], normalize(f["emb"]).T
        assert np.array_equal(rows, sorted(known))
    assert len(q) == len(records)
    parts = []
    ranks = []
    reference = []
    if split in ("val", "sim"):
        gold = gold_indices(records)
    previous = retrieval.CACHE
    try:
        with tempfile.TemporaryDirectory() as work:
            retrieval.CACHE = Path(work)
            retrieval.build_lexical(view, include_known=not blind)
            retrieval.build_dense(view, ("C5", "C6"))
            for sl, x in retrieval.batches(view, ("C5", "C6"), include_known=not blind):
                c8 = q[sl] @ docs
                base, c5, c6, large = [zscore(v) for v in (x["base"], x["C5"], x["C6"], c8)]
                if split == "sim":
                    reference.append(topk(base + 1.5 * c6, 50))
                seed = base + c5 + 0.5 * c6 + 2 * large
                if known:
                    kr = zscore(q[sl] @ held)
                    seed[:, rows] += 0.5 * np.maximum(kr - 3, 0)
                idx, _ = topk(seed, 500)
                block = {"idx": idx}
                for key, raw in dict(x, C8=c8, zbase=base, z5=c5, z6=c6, z8=large).items():
                    if key not in ("base", "fields"):
                        block[key] = np.take_along_axis(raw, idx, 1)
                block["zfields"] = np.take_along_axis(zscore(x["fields"]), idx, 1)
                if known:
                    pos = np.full(docs.shape[1], -1, dtype=int)
                    pos[rows] = np.arange(len(rows))
                    j = pos[idx]
                    block["review_cos_z"] = np.where(j >= 0, np.take_along_axis(kr, j, 1), np.nan)
                else:
                    block["known"] = np.zeros_like(block["meta"])
                    block["expanded"] = block["meta"]
                    block["review_cos_z"] = np.full_like(block["meta"], np.nan)
                parts.append(block)
                if split in ("val", "sim"):
                    ranks.append(
                        np.stack(
                            [
                                catalog_rank(v, gold[sl])
                                for v in (x["meta"], x["base"], x["C5"], x["C6"], c8, seed)
                            ],
                            axis=1,
                        )
                    )
    finally:
        retrieval.CACHE = previous
    out = {k: np.vstack([b[k] for b in parts]) for k in parts[0]}
    idx = out["idx"]
    out["char"] = character_scores([query_text(t) for t in records], idx)
    out["category"] = category(view, idx)
    out["qid"] = qid
    assert all(np.isfinite(v).all() for k, v in out.items() if k not in ("qid", "review_cos_z"))
    path = RUNS / f"stage1_v2_broad_{split}.npz"
    np.savez(path, **out)
    if reference:
        ids, scores = zip(*reference)
        np.savez(
            RUNS / "bert_v2_reference_pool.npz",
            idx=np.vstack(ids),
            scores=np.vstack(scores),
            qid=qid,
        )
    if ranks:
        np.savez(
            RUNS / f"stage1_v2_ranks_{split}.npz",
            qid=qid,
            ranks=np.vstack(ranks),
            columns=["meta", "base", "C5", "C6", "C8", "seed"],
        )
    print(split, "broad", idx.shape, path.stat().st_size, flush=True)


def catalog_rank(values, gold):
    """One-based, ties broken by catalog row."""
    match = values[np.arange(len(gold)), gold, None]
    return (
        1
        + (values > match).sum(1)
        + ((values == match) & (np.arange(values.shape[1]) < gold[:, None])).sum(1)
    )


def raw_scores(f, w8=2.0, kr=0.5, fields=0.05, char=0.15, cat=0.025, bm25=1.0):
    s = bm25 * f["zbase"] + f["z5"] + 0.5 * f["z6"] + w8 * f["z8"]
    s += kr * np.maximum(np.nan_to_num(f["review_cos_z"]) - 3, 0)
    return s + fields * f["zfields"] + char * zrows(f["char"]) + cat * zrows(f["category"])


def select(split, scores, corrected):
    order = np.argsort(-corrected, axis=1, kind="stable")[:, :100]
    with np.load(RUNS / f"stage1_v2_broad_{split}.npz") as f:
        block = {
            k: np.take_along_axis(f[k], order, 1)
            for k in f.files
            if k != "qid" and k not in ("zbase", "z5", "z6", "z8", "zfields")
        }
        block["qid"] = f["qid"]
    block["scores"] = np.take_along_axis(scores, order, 1).astype(np.float32)
    block["selection"] = np.take_along_axis(corrected, order, 1).astype(np.float32)
    idx = block["idx"]
    assert idx.shape == (len(scores), 100) and (np.diff(np.sort(idx, axis=1), axis=1) > 0).all()
    target = RUNS / f"stage1_v2_{split}.npz"
    if target.exists():
        with np.load(target) as old:
            assert all(
                np.array_equal(old[k], v, equal_nan=v.dtype.kind == "f") for k, v in block.items()
            )
    else:
        np.savez(target, **block)
    print(target, idx.shape, flush=True)
