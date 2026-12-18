"""Score exact stage1_v2 candidate IDs. Shards cut a split along query boundaries."""

import time

import numpy as np
import torch

from .data import get_instances
from .finetune import MODEL_DIR
from .large_fit import CONFIG
from .large_inputs import RUNS, TAGS, pad
from .packed import PackedRanker, SinglePacker
from .rerank import CrossEncoder


def load_cross(name, corpus, device):
    model = (PackedRanker if name == "E5-warm" else CrossEncoder)(corpus.backbone)
    filename = "cross_encoder.pt" if name == "BERT" else TAGS[name] + ".pt"
    state = torch.load(MODEL_DIR / filename, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    return model.eval().to(device)


def bert_pair(pack, query, row):
    # Fast BERT tokenizer's longest-first allocation, preserving the original segment IDs.
    d = pack.docs[row]
    n = min(len(query), max(254 + int(len(query) > len(d)), 509 - len(d)))
    return np.concatenate([[pack.cls], query[:n], [pack.sep], d[: 509 - n], [pack.sep]]), n + 2


def candidates(split):
    with np.load(RUNS / f"stage1_v2_{split}.npz") as f:
        idx, qid = f["idx"], f["qid"]
    records = get_instances({"sim": "val", "blind": "test"}.get(split, split))
    assert np.array_equal(qid, [t["query_id"] for t in records])
    assert idx.shape == (len(records), 100) and idx.min() >= 0 and idx.max() < 50000
    assert (np.diff(np.sort(idx, axis=1), axis=1) > 0).all()
    return idx, qid


def score_stem(name, split, depth):
    return f"{TAGS[name]}_{split}" + (f"_top{depth}" if depth != 100 else "")


def scoring_pool(name, split, depth=100):
    if split in ("test", "blind") and name in ("E4", "E5", "E5-meta"):
        raise ValueError("Retired evidence-aware models are excluded from test ranking")
    if split == "blind":
        assert name == "BERT" and depth == 100
        with np.load(RUNS / "stage1_v2_blind.npz") as pool:
            assert not pool["known"].any() and np.isnan(pool["review_cos_z"]).all()
    idx, qid = candidates(split)
    if depth == 100:
        return idx, qid
    assert split == "test" and name == "E5-warm" and depth in (50, 60)
    stem = score_stem(name, split, depth)
    with np.load(RUNS / f"{stem}_pool.npz") as pool:
        cols = pool["columns"]
        assert cols.shape == (len(qid), depth) and cols.min() >= 0 and cols.max() < 100
        assert (np.diff(np.sort(cols, axis=1), axis=1) > 0).all()
        assert np.array_equal(qid, pool["qid"])
        expected = np.take_along_axis(idx, cols, 1)
        assert np.array_equal(pool["idx"], expected)
    return expected, qid


@torch.inference_mode()
def score(name, model, corpus, split, device, batch, shard, count, smoke, pool, output=None):
    idx, qid = pool
    start, stop = len(idx) * shard // count, len(idx) * (shard + 1) // count
    if smoke and name != "E5-warm":
        stop = min(stop, start + 64)
    idx, qid = idx[start:stop], qid[start:stop]
    q, known = corpus.split("test" if split == "blind" else split)
    if split == "blind":
        assert name == "BERT"
        known = {}
    if corpus.metadata_only:
        assert not known
    q = q[start:stop]
    limit = 512 if name == "BERT" else CONFIG[name][3]
    pack = SinglePacker(corpus, limit) if name == "E5-warm" else corpus.packer(limit)
    qlen = np.array([sum(map(len, parts)) for parts in q])
    dlen = np.array(list(map(len, corpus.docs)))
    if name == "BERT":
        q = [np.concatenate(parts) for parts in q]
    else:
        for i, parts in known.items():
            dlen[i] += len(pack.prefix) + sum(map(len, parts))
    lengths = qlen[:, None] + dlen[idx] + (4 if name == "E5-warm" else 3)
    order = np.argsort(-np.minimum(lengths.ravel(), limit), kind="stable")
    if smoke:
        # E5-warm samples 32 length quantiles of the full pool to budget its four shards.
        blocks = np.linspace(0, len(order) // batch - 1, min(32, len(order) // batch), dtype=int)
        order = np.concatenate([order[i * batch : (i + 1) * batch] for i in blocks])
    logits = np.full(idx.size, np.nan, np.float32)
    tokens = 0
    tic = time.monotonic()
    for i in range(0, len(order), batch):
        flat = order[i : i + batch]
        qi, di = np.divmod(flat, idx.shape[1])
        pairs = zip(qi, idx[qi, di])
        segment = None
        if name == "BERT":
            rows, offsets = zip(*(bert_pair(pack, q[a], d) for a, d in pairs))
            ids, mask = pad(rows, pack.pad, device)
            column = torch.arange(ids.size(1), device=device)
            segment = (column >= torch.as_tensor(offsets, device=device)[:, None]).long() * mask
        elif name == "E5-warm":
            rows, offsets = zip(*(pack.pair(q[a], d, []) for a, d in pairs))
            ids, mask = pad(rows, corpus.tok.pad_token_id, device)
            segment = torch.as_tensor(offsets, device=device)[:, None]
        else:
            rows = [pack.pair(q[a], d, known.get(d, ())) for a, d in pairs]
            ids, mask = pad(rows, pack.pad, device)
        tokens += ids.numel()
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits[flat] = model(ids, mask, segment).reshape(-1).float().cpu().numpy()
        if i and i % (batch * 1000) == 0:
            print(
                name,
                split,
                shard,
                i,
                "of",
                len(order),
                "pairs/s",
                i / (time.monotonic() - tic),
                flush=True,
            )
    elapsed = time.monotonic() - tic
    assert np.isfinite(logits[order]).all()
    print(
        name,
        split,
        shard,
        start,
        stop,
        "pairs",
        len(order),
        "seconds",
        elapsed,
        "pairs/s",
        len(order) / elapsed,
        "padded_tokens",
        tokens,
        "over_cap",
        int((lengths > limit).sum()),
        "max",
        lengths.max(),
        flush=True,
    )
    if smoke:
        return
    stem = score_stem(name, split, idx.shape[1])
    path = output or RUNS / f"{stem}_{shard}of{count}.npz"
    if path.exists():
        raise FileExistsError(path)
    np.savez(
        path,
        idx=idx,
        qid=qid,
        ce=logits.reshape(idx.shape),
        start=start,
        stop=stop,
        exceed=(lengths > limit).sum(),
        max_length=lengths.max(),
        seconds=elapsed,
    )


def merge(name, split, count, depth=100):
    idx, qid = scoring_pool(name, split, depth)
    stem = score_stem(name, split, depth)
    full = np.full(idx.shape, np.nan, np.float32)
    exceed = maximum = stop = 0
    elapsed = 0.0
    for shard in range(count):
        with np.load(RUNS / f"{stem}_{shard}of{count}.npz") as f:
            start = int(f["start"])
            assert start == stop == len(idx) * shard // count
            stop = int(f["stop"])
            assert stop == len(idx) * (shard + 1) // count
            assert np.array_equal(idx[start:stop], f["idx"]) and np.array_equal(
                qid[start:stop], f["qid"]
            )
            assert full[start:stop].shape == f["ce"].shape
            full[start:stop] = f["ce"]
            exceed += int(f["exceed"])
            maximum = max(maximum, int(f["max_length"]))
            elapsed += float(f["seconds"])
    assert stop == len(idx) and np.isfinite(full).all()
    target = RUNS / f"{stem}.npz"
    if target.exists():
        with np.load(target) as f:
            assert (
                np.array_equal(idx, f["idx"])
                and np.array_equal(full, f["ce"])
                and np.array_equal(qid, f["qid"])
            )
    else:
        np.savez(target, idx=idx, qid=qid, ce=full)
    print(
        name,
        split,
        "merged",
        idx.shape,
        "over_cap",
        exceed,
        "max",
        maximum,
        "worker_seconds",
        elapsed,
        flush=True,
    )
