"""Small input, training and scoring invariants. Does not fit a model."""

import random

import numpy as np
import torch

from experiments.baseline import E3_SHA, replay
from experiments.checks import test_aware, test_correction, test_split
from src.data import get_instances, gold_indices, product_texts, query_text
from src.large_fit import document_ids
from src.large_inputs import Corpus, RUNS
from src.large_score import bert_pair
from src.packed import DOC_TOKENS, WIDTH, ListPacker
from src.train_reviews import evidence

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def check_tokens():
    for name in ("C8", "E4", "BERT"):
        corpus = Corpus(name)
        for split, expected in [("train", 0), ("val", 0), ("sim", 19000), ("test", 20000)]:
            q, held = corpus.split(split)
            records, _ = evidence(split)
            assert len(q) == len(records) and len(held) == expected
            assert all(len(reviews) == (3 if split == "sim" else 5) for reviews in q)
            assert all(len(reviews) == (2 if split == "sim" else 5) for reviews in held.values())
            if split == "sim":
                assert np.isin(gold_indices(records), list(held)).sum() == 1000
        if name == "C8":
            pack = ListPacker(corpus)
            docs = np.arange(WIDTH)[::-1]
            row, pos = pack.row(q[0], docs)
            other, alt = pack.row(q[0], docs)
            assert len(row) == len(other) <= 2048 and not np.array_equal(pos, alt)
            for d, j, k in zip(docs, pos, alt):
                block = corpus.single([corpus.docs[d]], DOC_TOKENS + 2)
                np.testing.assert_array_equal(row[j : j + len(block)], block)
                np.testing.assert_array_equal(other[k : k + len(block)], block)
            batch = pack([(q[0], docs), (q[1], docs)])
            assert batch.positions.shape == (2, WIDTH)
            marker = torch.gather(batch.input_ids, 1, batch.positions)
            assert (marker == corpus.tok.cls_token_id).all()
            print("Packed query, slot permutation and marker checks passed", flush=True)
            del pack
        if name == "BERT":
            pack = corpus.packer(512)
            for a, b in [(301, 300), (300, 300), (300, 301), (200, 400), (400, 200)]:
                dummy = type("Pack", (), dict(cls=pack.cls, sep=pack.sep, docs=[[1] * b]))
                _, cut = bert_pair(dummy, np.ones(a, dtype=int), 0)
                expected = corpus.tok(
                    "red " * a, "green " * b, truncation="longest_first", max_length=512
                )
                assert cut == expected["token_type_ids"].index(1)
            docs = product_texts()
            idx = np.load(RUNS / "stage1_test.npz")["idx"][:64, 0]
            for i, d in enumerate(idx):
                expected = corpus.tok(
                    query_text(records[i]), docs[d], truncation="longest_first", max_length=512
                )
                pair, cut = bert_pair(pack, np.concatenate(q[i]), d)
                assert np.array_equal(expected["input_ids"], pair), i
                assert np.array_equal(expected["token_type_ids"], np.arange(len(pair)) >= cut), i
        del corpus
        print(name, "token and evidence checks passed", flush=True)


if __name__ == "__main__":
    assert document_ids([10, 11, 12], [12, 10, 17, 17, 18]) == [10, 11, 12, 17, 18]
    test_aware()
    test_correction()
    test_split()
    assert len(set(gold_indices(get_instances("train_full")))) == 20000
    metrics, sha = replay()
    assert sha == E3_SHA
    print("baseline", metrics, sha, flush=True)
    check_tokens()
