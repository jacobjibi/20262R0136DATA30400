"""C9 query map and metadata-only candidate scores in the fixed retrieval pools."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import relative, rival_stats
from .finetune import MODEL_DIR
from .large_inputs import RUNS
from .stack import competitors
from .v2 import c8_emb


def adapt(layer, q):
    return F.normalize(q + layer(q), dim=-1)


@torch.inference_mode()
def pool_scores(name, split, idx):
    q = torch.from_numpy(c8_emb(split + "_queries"))
    docs = torch.from_numpy(c8_emb("products"))
    layer = nn.Linear(q.shape[1], q.shape[1], bias=False)
    weights = torch.load(MODEL_DIR / f"c9_{name}.pt", map_location="cpu", weights_only=True)
    layer.load_state_dict(weights, strict=True)
    vectors = adapt(layer, q)
    out = []
    for start in range(0, len(q), 128):
        sl = slice(start, start + 128)
        out.append(torch.bmm(docs[idx[sl]], vectors[sl].unsqueeze(-1)).squeeze(-1).numpy())
    return np.vstack(out)


def adapter_features(name, idx, qid, x, columns):
    """Use training competitors only for the paired development views."""
    test = idx.ndim == 2
    rival_ids = None if test else competitors("stage1_v2")[0]
    rivals = None if test else pool_scores(name, "train", rival_ids)
    parts = []
    for i, split in enumerate(("test",) if test else ("val", "sim")):
        ids = idx if test else idx[:, i]
        matrix = x if test else x[:, i]
        pred = pool_scores(name, split, ids)
        assert pred.shape == ids.shape and np.isfinite(pred).all()
        cache = RUNS / f"c9_{name}_{split}.npz"
        if not test and cache.is_file():
            with np.load(cache) as f:
                assert np.array_equal(f["idx"], ids) and np.array_equal(qid, f["qid"])
                np.testing.assert_allclose(pred, f["scores"], atol=2e-6, rtol=0)
        fields = {"C9_delta": pred - matrix[..., columns.index("C8")]}
        relative(fields, "C9", pred)
        values = pred if test else np.vstack([pred, rivals])
        fields.update(rival_stats(ids, rival_ids, [("C9", values)]))
        del fields["appearances"]
        assert len(fields) == 10
        parts.append(np.stack(list(fields.values()), axis=-1, dtype=np.float32))
    return (parts[0] if test else np.stack(parts, axis=1)), list(fields)


def add_adapter(name, idx, qid, x, columns, cut):
    """Keep local score features separate from cross-query competition."""
    if not name:
        return x, columns, cut
    assert name in ("control", "blind")
    added, names = adapter_features(name, idx, qid, x, columns)
    assert names[:6] == ["C9_delta", "C9", "C9_z", "C9_rank", "C9_prob", "C9_gap"]
    x = np.concatenate([x[..., :cut], added[..., :6], x[..., cut:], added[..., 6:]], axis=-1)
    columns = columns[:cut] + names[:6] + columns[cut:] + names[6:]
    assert len(set(columns)) == len(columns) == x.shape[-1]
    return x, columns, cut + 6
