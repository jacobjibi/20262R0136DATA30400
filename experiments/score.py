"""Pack disjoint E4/E5 inputs, audit truncation, and score sorted candidate batches."""
import argparse
import time
import random
import numpy as np
import torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from transformers import AutoTokenizer

from src.aware import PairPacker, review_tokens
from src.data import load_catalog
from src.finetune import MODEL_DIR, amp_dtype
from src.rerank import CrossEncoder
from src.train_reviews import evidence
from src.utils import get_device
from .baseline import RUNS
from .competition import save_grid
from .cross import CONFIG


def inputs(tok, pack, split, idx):
    records, known = evidence(split)
    q = review_tokens(tok, records)
    held = {}
    if known:
        held = dict(zip(known, review_tokens(tok, [{"reviews": r} for r in known.values()])))
    qlen = np.array([sum(map(len, revs)) for revs in q])
    dlen = np.array(list(map(len, pack.docs)))
    for row, revs in held.items():
        dlen[row] += len(pack.prefix) + sum(map(len, revs))
    lengths = qlen[:, None] + dlen[idx] + 3
    return q, held, lengths


@torch.inference_mode()
def score(model, pack, qs, known, idx, lengths, batch, device, bench=False):
    dtype = amp_dtype(device, model.model.config.model_type)
    out = np.empty(idx.size, np.float32)
    order = np.argsort(-np.minimum(lengths.ravel(), pack.limit), kind="stable")
    if bench:
        chunks = np.arange(0, len(order), batch)
        order = np.concatenate([order[i:i+batch] for i in chunks[np.linspace(0, len(chunks)-2, 50, dtype=int)]])
    total = 0
    start = time.perf_counter()
    for i in range(0, len(order), batch):
        rows = order[i:i+batch]
        qi, di = np.divmod(rows, idx.shape[1])
        ids = idx[qi, di]
        b = pack([(qs[a], [(d, known.get(d, []))]) for a, d in zip(qi, ids)]).to(device)
        total += b["input_ids"].numel()
        with torch.autocast(device_type=device, dtype=dtype, enabled=dtype is not None):
            out[rows] = model(**b).cpu().numpy()
    elapsed = time.perf_counter() - start
    assert np.isfinite(out[order]).all()
    print("pairs", len(order), "padded tokens", total, "seconds", elapsed, "pairs/s", len(order)/elapsed)
    if not bench:
        return out.reshape(idx.shape)


def run(name, stage, splits, batch, mode):
    start = time.perf_counter()
    device = get_device()
    backbone, limit = CONFIG[name]
    tok = AutoTokenizer.from_pretrained(backbone)
    pack = PairPacker(tok, limit)
    assert len(pack.docs) == len(load_catalog())
    if mode != "lengths":
        model = CrossEncoder(backbone)
        if mode == "score":
            model.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", map_location="cpu", weights_only=True))
        assert all(p.dtype == torch.float32 for p in model.parameters())
        model.eval().to(device)
    rows = []
    for split in splits:
        idx = np.load(RUNS / f"{stage}_{split}.npz")["idx"][:, :100]
        q, held, lengths = inputs(tok, pack, split, idx)
        for cap in ([1280, 1536, 8192] if name == "E5" else [512, 768]):
            row = dict(model=name, stage=stage, split=split, cap=cap, pairs=idx.size,
                       exceed=int((lengths > cap).sum()), maximum=int(lengths.max()),
                       used_tokens=int(np.minimum(lengths, cap).sum()))
            rows.append(row)
            print(row)
        if mode == "lengths":
            continue
        if mode == "bench":
            score(model, pack, q, held, idx, lengths, batch, device, True)
            continue
        chunks = []
        for i in range(0, len(idx), 500):
            path = RUNS / f"{name}_{stage}_{split}_{i}.npz"
            sl = slice(i, i+500)
            if not path.exists():
                ce = score(model, pack, q[sl], held, idx[sl], lengths[sl], batch, device)
                np.savez(path, idx=idx[sl], ce=ce)
            with np.load(path) as f:
                assert np.array_equal(f["idx"], idx[sl])
                chunks.append(f["ce"])
            print(name, split, i+len(idx[sl]), "cumulative seconds", time.perf_counter() - start)
        np.savez_compressed(RUNS / f"{name}_{split}.npz", idx=idx, ce=np.vstack(chunks))
    if mode == "lengths":
        save_grid(f"{name}_{stage}_lengths", rows)
    print("seconds", time.perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=CONFIG)
    parser.add_argument("mode", choices=["lengths", "bench", "score"])
    parser.add_argument("splits", nargs="+", choices=["val", "sim", "test"])
    parser.add_argument("--stage", choices=["stage1", "stage1_v2"], default="stage1_v2")
    parser.add_argument("--batch", type=int, default=16)
    cfg = parser.parse_args()
    run(cfg.name, cfg.stage, cfg.splits, cfg.batch, cfg.mode)
