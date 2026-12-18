"""Verify the metadata-only sampler, the scoring path and the retired-model guard."""

import random

import numpy as np
import torch

from src.aware import MetaGroups
from src.data import get_instances, gold_indices, load_catalog, product_text, review_texts
from src.finetune import norm_title
from src.large_inputs import Corpus
from src.large_score import candidates, scoring_pool
from src.packed import SinglePacker
from src.rerank import negative_pools

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def verify():
    corpus = Corpus("E5-warm")
    for split in ("val", "sim", "test"):
        q, known = corpus.split(split)
        assert not known and all(len(reviews) == (3 if split == "sim" else 5) for reviews in q)
        idx, qid = candidates(split)
        assert len(q) == len(qid)
        packer = SinglePacker(corpus)
        for i in range(64):
            ids, position = packer.pair(q[i], idx[i, 0], [])
            assert len(ids) <= 1024 and ids[position] == corpus.tok.cls_token_id
        print(split, "metadata only", len(q), flush=True)
    for name in ("E4", "E5", "E5-meta"):
        try:
            scoring_pool(name, "test")
        except ValueError as exc:
            assert "Retired" in str(exc)
        else:
            raise AssertionError("Retired evidence scorer accepted")
    reviews, known = corpus.split("train")
    idx, _ = candidates("train")
    train = get_instances("train")
    gold = gold_indices(train)
    assert not known
    # Check the cache independently against fresh tokenization in the actual fit order.
    sample = np.random.default_rng(42).permutation(len(train))[:512]
    for i in sample:
        original = [*review_texts(train[i]), product_text(load_catalog()[gold[i]])]
        token_ids = corpus.tok(original, add_special_tokens=False, verbose=False)["input_ids"]
        for observed, expected in zip([*reviews[i], corpus.docs[gold[i]]], token_ids, strict=True):
            np.testing.assert_array_equal(observed, expected)
    titles = [norm_title(c["title"]) for c in load_catalog()]
    pools = negative_pools(idx, gold, titles, top=100)
    sampler = MetaGroups(reviews, gold, pools, group_size=12)
    rng = np.random.default_rng(42)
    counts = np.zeros(6, dtype=int)
    widths = []
    for _ in range(2):
        for i in rng.permutation(len(gold)):
            q, docs = sampler[i]
            assert len(docs) == len(set(d for d, _ in docs)) == 12
            assert docs[0][0] == gold[i] and all(not ev for _, ev in docs)
            assert all(titles[d] != titles[gold[i]] for d, _ in docs[1:] if titles[gold[i]])
            assert len(q) == len({id(r) for r in q}) and len(q) in (3, 5)
            counts[len(q)] += 1
            if len(widths) < len(sample):
                group = packer([(q, docs)])
                rows = group.input_ids.numpy()
                assert rows.shape[0] == 12 and rows.shape[1] <= 1024
                expected, pos = packer.pair(q, gold[i], [])
                assert np.array_equal(rows[0, : group.attention_mask[0].sum()], expected)
                assert group.positions[0, 0] == pos
                assert (group.input_ids.gather(1, group.positions) == corpus.tok.cls_token_id).all()
                widths.append(len(np.unique(rows, axis=0)))
    assert counts.sum() == 36000 and 0.73 < counts[5] / counts.sum() < 0.77
    assert np.mean(widths) > 11
    print("verified 512 source groups, mean distinct packed inputs", np.mean(widths), flush=True)
    print(
        "sampled", counts[3], "short", counts[5], "full, no evidence on", 12 * counts.sum(), "pairs"
    )


if __name__ == "__main__":
    verify()
