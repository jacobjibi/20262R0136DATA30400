"""Small regression checks for the training and fusion paths."""
import ast
import json
from pathlib import Path
import random
import numpy as np
import torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from src.finetune import Collator, amp_dtype


def checkpoint_guards():
    for path in (next(Path(".").glob(f"0{i}_*.ipynb")) for i in (5, 6, 7)):
        guards = []
        for c in json.loads(path.read_text())["cells"]:
            if c["cell_type"] != "code":
                continue
            tree = ast.parse("".join(c["source"]))
            guarded = {child for node in ast.walk(tree) if isinstance(node, ast.If)
                       and ast.unparse(node.test) == "not SMOKE"
                       for stmt in node.body for child in ast.walk(stmt)}
            guards += [node in guarded for node in ast.walk(tree)
                       if isinstance(node, ast.Call) and ast.unparse(node.func) == "torch.save"]
        assert guards and all(guards), path


def test_training():
    from unittest.mock import patch

    collate = Collator(lambda texts, **kw: texts, ["a", "b", "c"])
    _, docs = collate([("q1", 0, 1), ("q2", 1, 2)])
    assert docs == ["a", "b", "c"], docs
    assert amp_dtype("cpu") is None
    with patch("torch.cuda.is_bf16_supported", return_value=False):
        assert amp_dtype("cuda", "deberta-v2") is None
        assert amp_dtype("cuda", "bert") == torch.float16
    with patch("torch.cuda.is_bf16_supported", return_value=True):
        assert amp_dtype("cuda", "deberta-v2") == torch.bfloat16
    if torch.backends.mps.is_available():
        assert amp_dtype("mps") is torch.bfloat16
    checkpoint_guards()


def test_correction():
    from src.fusion import capped_sinkhorn, claims, hub_correct, rank_by, softmax_rows
    ids = np.array([[0, 1, 2], [0, 2, 1], [0, 3, 4]])
    values = np.array([[3., 2., 1.], [2., 3., 1.], [4., 1., 2.]])
    p = softmax_rows(values, 1)
    first = capped_sinkhorn(ids, p, steps=1)
    assert np.allclose(first.sum(1), 1)
    assert np.allclose(first[:, 1] / first[:, 2], p[:, 1] / p[:, 2])
    assert np.array_equal(rank_by(ids, first), hub_correct(ids, values, beta=1, tau=1)[0])
    assert claims(ids, capped_sinkhorn(ids, p, steps=100)).max() <= 1 + 1e-8
    assert np.allclose(capped_sinkhorn(ids, p, cap=3), p)


def test_split():
    from src.data import get_instances, gold_indices, query_text
    from src.train_reviews import evidence, simulation_split
    q, d = evidence("sim")
    old, _, mask = simulation_split(get_instances("val"))
    assert [query_text(t) for t in q] == old
    assert len(d) == 19000 and mask.sum() == 1000
    assert all(len(t["reviews"]) == 3 for t in q)
    assert all(len(r) == 2 for r in d.values())
    assert np.array_equal(mask, np.isin(gold_indices(q), list(d)))
    q_ids = {id(r) for t in q for r in t["reviews"]}
    assert q_ids.isdisjoint(id(r) for revs in d.values() for r in revs)


def test_aware():
    from src.aware import AwareGroups, PairPacker, prefixes

    reviews = [list(range(5)), list(range(5, 10))]
    groups = AwareGroups(reviews, [1, 2], [[2, 3], [1, 3]], group_size=3)
    modes = set()
    for _ in range(100):
        q, docs = groups[0]
        known = dict(docs)
        assert set(q).isdisjoint(known[1]) and sorted(q + known[1]) == reviews[0]
        assert 2 <= len(known[2]) <= 5 and set(known[2]) <= set(reviews[1])
        assert not known[3]
        modes.add((len(q), len(known[1])))
    assert modes == {(3, 2), (5, 0)}
    assert list(map(len, prefixes([[1], [2]*20, [3]*20], 9))) == [1, 4, 4]
    pack = PairPacker.__new__(PairPacker)
    pack.limit, pack.docs, pack.prefix = 32, [[20]*100], [30]
    pack.cls, pack.sep, pack.pad = 1, 2, 0
    pair = pack.pair([[10+i]*50 for i in range(5)], 0, [[40]*50, [41]*50])
    assert len(pair) == 32 and set(pair) == {1, 2, 10, 11, 12, 13, 14, 20, 30, 40, 41}


if __name__ == "__main__":
    test_training()
    test_correction()
    test_split()
    test_aware()
