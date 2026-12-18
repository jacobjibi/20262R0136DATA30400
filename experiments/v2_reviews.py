"""Support from individual reviews, measured against all 50,000 metadata documents."""

import argparse
import random
import time

import numpy as np
import torch

from src.data import product_texts, review_texts
from src.finetune import BiEncoder, MODEL_DIR
from src.large_fit import device_check, encode_rows
from src.large_inputs import Corpus, RUNS, TAGS
from src.large_score import candidates
from src.lexical import Analyzer, BM25Index
from src.train_reviews import evidence
from src.v2 import c8_emb

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def summary(values, hits):
    ordered = np.sort(values, axis=1)
    assert values.shape == hits.shape and values.shape[1] in (3, 5)
    return dict(
        mean=values.mean(1),
        maximum=ordered[:, -1],
        minimum=ordered[:, 0],
        top2_mean=ordered[:, -2:].mean(1),
        median=ordered[:, values.shape[1] // 2],
        std=values.std(1),
        count_in_top50=hits.sum(1),
    )


@torch.inference_mode()
def run(name, batch, splits, smoke):
    if name == "C8":
        device = device_check()
        corpus = Corpus(name)
        model = BiEncoder(corpus.backbone)
        state = torch.load(MODEL_DIR / f"{TAGS[name]}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model.eval().to(device)
        docs = torch.from_numpy(c8_emb("products")).to(device).T
    else:
        index = BM25Index(Analyzer(), k1=8, b=1, qtf="log").fit(product_texts(title_repeat=3))

    for split in splits:
        target = RUNS / f"stage1_v2_reviews_{name}_{split}.npz"
        if target.exists() and not smoke:
            raise FileExistsError(target)
        idx, qid = candidates(split)
        reviews = (
            corpus.split(split)[0]
            if name == "C8"
            else [review_texts(t) for t in evidence(split)[0]]
        )
        if smoke:
            idx, qid, reviews = idx[:256], qid[:256], reviews[:256]
        n = 3 if split == "sim" else 5
        assert len(idx) == len(reviews) and all(len(row) == n for row in reviews)
        start = time.monotonic()
        blocks = []
        for i in range(0, len(idx), 128):
            items = idx[i : i + 128]
            rows = [r for q in reviews[i : i + 128] for r in q]
            if name == "C8":
                packed = [corpus.single([r], 768) for r in rows]
                vectors = encode_rows(model, packed, corpus.tok.pad_token_id, batch, device)
                full = vectors.float() @ docs
            else:
                full = torch.from_numpy(index.score(rows))
            assert full.shape == (len(rows), 50000)
            columns = torch.as_tensor(
                np.repeat(items, n, axis=0), dtype=torch.long, device=full.device
            )
            matched = full.gather(1, columns)
            threshold = full.topk(50, dim=1).values[:, -1:]
            # Include ties at 50. Empty lexical matches never count as supporting reviews.
            hits = matched >= threshold
            if name == "BM25":
                hits &= matched > 0
            shape = (len(items), n, items.shape[1])
            blocks.append(
                summary(matched.cpu().numpy().reshape(shape), hits.cpu().numpy().reshape(shape))
            )
        features = {
            f"{name}_review_{key}": np.vstack([b[key] for b in blocks]) for key in blocks[0]
        }
        assert all(v.shape == idx.shape and np.isfinite(v).all() for v in features.values())
        assert (features[f"{name}_review_count_in_top50"] <= n).all()
        elapsed = time.monotonic() - start
        print(
            name,
            split,
            len(idx) * n,
            "reviews",
            elapsed,
            "seconds",
            len(idx) * n / elapsed,
            "reviews/s",
            flush=True,
        )
        if not smoke:
            np.savez(target, idx=idx, qid=qid, **features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["BM25", "C8"])
    parser.add_argument("batch", type=int)
    parser.add_argument("splits", nargs="+", choices=["val", "sim", "test"])
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    example = np.array([[[1], [4], [2], [0], [3]]], dtype=np.float32)
    stats = summary(example, example > 2)
    assert stats["top2_mean"].item() == 3.5 and stats["count_in_top50"].item() == 2
    assert stats["median"].item() == 2 and stats["minimum"].item() == 0
    run(a.name, a.batch, a.splits, a.smoke)
