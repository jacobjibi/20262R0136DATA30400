"""E7. Compare sixteen compressed products in one ModernBERT context."""

import numpy as np
import torch
from torch import nn
from transformers import BatchEncoding

from .finetune import BiEncoder, MODEL_DIR
from .large_inputs import TAGS, pad
from .rerank import GroupDataset
from .v2_matching import mix, project

WIDTH = 16
DOC_TOKENS = 80


class PackedGroups(GroupDataset):
    def __getitem__(self, i):
        reviews, candidates = super().__getitem__(i)
        order = self.rng.permutation(5)[: self.rng.choice([3, 5])]
        return [reviews[j] for j in order], candidates


class SinglePacker:
    """Keep the E7 candidate marker while showing a single metadata document."""

    def __init__(self, corpus, limit=1024):
        self.corpus, self.limit = corpus, limit

    def pair(self, query, doc, known):
        assert not known
        meta = self.corpus.docs[doc]
        room = self.limit - min(self.limit // 2, len(meta) + 2)
        q = self.corpus.single(query, room)
        d = self.corpus.single([meta], self.limit - len(q))
        assert len(q) + len(d) <= self.limit
        return np.concatenate((q, d)), len(q)

    def __call__(self, batch):
        rows, positions = zip(*(self.pair(q, d, k) for q, docs in batch for d, k in docs))
        ids, mask = pad(rows, self.corpus.tok.pad_token_id, "cpu")
        return BatchEncoding(
            dict(input_ids=ids, attention_mask=mask, positions=torch.tensor(positions)[:, None])
        )


class ListPacker:
    def __init__(self, corpus, limit=2048):
        self.corpus = corpus
        self.limit = limit
        self.rng = np.random.default_rng(42)

    def row(self, query, docs):
        assert len(docs) == len(set(docs)) == WIDTH
        room = self.limit - WIDTH * (DOC_TOKENS + 2)
        parts = [self.corpus.single(query, room)]
        cursor = len(parts[0])
        positions = np.empty(WIDTH, dtype=np.int64)
        # The sequence order is hidden from the loss. Restore the original candidate order.
        for i in self.rng.permutation(WIDTH):
            positions[i] = cursor
            doc = self.corpus.docs[docs[i]]
            parts.append(self.corpus.single([doc], DOC_TOKENS + 2))
            cursor += len(parts[-1])
        assert cursor <= self.limit
        return np.concatenate(parts), positions

    def __call__(self, batch):
        rows, positions = zip(*(self.row(q, docs) for q, docs in batch))
        ids, mask = pad(rows, self.corpus.tok.pad_token_id, "cpu")
        return BatchEncoding(
            dict(
                input_ids=ids, attention_mask=mask, positions=torch.from_numpy(np.stack(positions))
            )
        )


class PackedRanker(nn.Module):
    def __init__(self, backbone, initialize=False):
        super().__init__()
        encoder = BiEncoder(backbone)
        if initialize:
            path = MODEL_DIR / f"{TAGS['C8']}.pt"
            encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model = encoder.bert
        self.readout = nn.Linear(self.model.config.hidden_size, 1, bias=False)

    def forward(self, input_ids, attention_mask, positions):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        row = torch.arange(len(input_ids), device=h.device)
        return self.readout(h[row[:, None], positions]).squeeze(-1).float()


def prefix_order(idx, base, products, scores, weight):
    """Return one score per original candidate. Only the leading 16 can move."""
    assert 0 <= weight <= 1 and idx.shape == base.shape
    order = np.argsort(-base, axis=1, kind="stable")
    head = order[:, :WIDTH]
    assert head.shape == scores.shape and np.isfinite(scores).all()
    assert np.array_equal(products, np.take_along_axis(idx, head, 1))
    combined = mix(np.take_along_axis(base, head, 1), scores, weight)
    order[:, :WIDTH] = np.take_along_axis(head, np.argsort(-combined, axis=1, kind="stable"), 1)
    return -np.argsort(order, axis=1)


def unseen_mass(idx, prob, known):
    """Weight metadata-only E7 by the current probability assigned to unseen products."""
    assert idx.shape == prob.shape
    mass = (prob * np.isin(idx, list(known))).sum(1, keepdims=True)
    return np.clip(1 - mass, 0, 1)


def update_head(idx, prob, products, scores, weight, *, additive=False):
    """Blend the top sixteen, preserving their total mass before a second assignment."""
    n = len(products)
    assert np.shape(weight) in ((), (n, 1)) and idx.shape == prob.shape
    assert np.min(weight) >= 0 and np.max(weight) <= 1
    head = np.argsort(-prob[:n], axis=1, kind="stable")[:, :WIDTH]
    assert head.shape == scores.shape and np.isfinite(scores).all()
    assert np.array_equal(products, np.take_along_axis(idx[:n], head, 1))
    old = np.take_along_axis(prob[:n], head, 1)
    logp = np.log(old)
    if additive:
        # A near-tie in E7 should then make only a small change, even on a flat head.
        new = logp + weight * scores
    else:
        new = mix(logp, scores, weight) * (logp.std(1, keepdims=True) + 1e-9)
    new = np.exp(new - new.max(1, keepdims=True))
    new *= old.sum(1, keepdims=True) / new.sum(1, keepdims=True)
    work = prob.copy()
    np.put_along_axis(work[:n], head, new, axis=1)
    return work


def rematch(idx, work, temperature):
    """Keep the original probability scale at T=1, including all unscored rivals."""
    assert temperature > 0
    if temperature != 1:
        work = work ** (1 / temperature)
        work /= work.sum(1, keepdims=True)
    return project(idx, work, cap=1.0, iterations=30)


def refine(idx, prob, products, scores, weight, temperature=1.0, *, additive=False):
    work = update_head(idx, prob, products, scores, weight, additive=additive)
    return rematch(idx, work, temperature)
