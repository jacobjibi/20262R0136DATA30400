"""Can other candidates help distinguish closely related products in the same list?"""

import random

import numpy as np
import torch

from experiments.competition import save_grid
from experiments.v2_distill import paired_results
from src.fusion import softmax_rows
from src.v2 import c8_emb
from src.v2_meta import labelled_views

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def peers(docs, idx, logits):
    """Weighted agreement with other products, excluding the current item."""
    outputs = []
    for start in range(0, len(idx), 64):
        batch = slice(start, start + 64)
        vec = docs[idx[batch]]
        sim = vec @ vec.transpose(0, 2, 1)
        diag = np.arange(idx.shape[1])
        sim[:, diag, diag] = -2
        near = np.partition(sim, -3, axis=2)[:, :, -3:]
        sim[:, diag, diag] = 0
        mean = sim.sum(2) / (idx.shape[1] - 1)
        p = softmax_rows(logits[batch], 0.75)
        support = (sim @ p[..., None])[..., 0] / (1 - p)
        outputs.append(np.stack([near.max(2), near.mean(2), mean, support, support - mean], -1))
    added = np.concatenate(outputs).astype(np.float32)
    assert np.isfinite(added).all() and abs(added[..., :4]).max() <= 1.0001
    return added


if __name__ == "__main__":
    ids = np.arange(5)[None, :]
    scores = ids.astype(float)
    example = peers(np.eye(5), ids, scores)
    assert not example.any()
    # A query with five identical products should have full agreement at every slot.
    np.testing.assert_allclose(peers(np.ones((5, 1)), ids, scores)[..., :4], 1)
    idx, _, x, y, columns, _ = labelled_views(["BERT"])
    docs = c8_emb("products")
    prior = x[..., columns.index("scores_z")] + x[..., columns.index("BERT_z")]
    feature = peers(docs, idx.reshape(-1, 100), prior.reshape(-1, 100)).reshape(*idx.shape, 5)
    combined = np.concatenate([x, feature], axis=-1)
    variants = [("matched", x), ("peers", combined)]
    save_grid("e6_bertv2_peers", paired_results(idx, y, variants))
