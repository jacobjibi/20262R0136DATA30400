"""E4 and E5. Training examples are assembled from disjoint review records."""
import numpy as np
import torch
from transformers import BatchEncoding

from .data import product_texts, review_texts
from .rerank import GroupDataset


def tokens(tok, texts):
    out = []
    for i in range(0, len(texts), 1024):
        rows = tok(texts[i:i+1024], add_special_tokens=False, verbose=False)["input_ids"]
        out.extend(np.asarray(row, dtype=np.int32) for row in rows)
    return out


def review_tokens(tok, examples):
    parts = [review_texts(t) for t in examples]
    enc = tokens(tok, [s for row in parts for s in row])
    n = len(parts[0])
    assert all(len(r) == n for r in parts)
    return [enc[i:i+n] for i in range(0, len(enc), n)]


class MetaGroups(GroupDataset):
    """Keep the candidate side metadata-only regardless of the query length."""

    def __getitem__(self, i):
        reviews, ids = super().__getitem__(i)
        count = 5 if self.rng.random() < 0.75 else 3
        order = self.rng.permutation(5)[:count]
        return [reviews[j] for j in order], [(row, []) for row in ids]


class AwareGroups(GroupDataset):
    """Retired diagnostic sampler. Review counts correlate with the positive label."""

    def __init__(self, reviews, gold, pools, group_size=12):
        super().__init__(reviews, gold, pools, group_size)
        self.known = dict(zip(gold, reviews))

    def __getitem__(self, i):
        revs, ids = super().__getitem__(i)
        shuffled = [revs[j] for j in self.rng.permutation(5)]
        seen = self.rng.random() < 0.5
        q, gold_reviews = (shuffled[:3], shuffled[3:]) if seen else (shuffled, [])
        docs = [(ids[0], gold_reviews)]
        for row in ids[1:]:
            own = self.known.get(row, [])
            if own:
                order = self.rng.permutation(5)[:self.rng.integers(2, 6)]
                own = [own[j] for j in order]
            docs.append((row, own))
        return q, docs


def prefixes(parts, budget):
    """Keep the beginning of each review and redistribute space from short reviews."""
    sizes = [len(p) for p in parts]
    if sum(sizes) > budget:
        for i, j in enumerate(sorted(range(len(parts)), key=sizes.__getitem__)):
            sizes[j] = min(sizes[j], budget // (len(parts) - i))
            budget -= sizes[j]
    return [p[:n] for p, n in zip(parts, sizes)]


class PairPacker:
    """Reserve room for known evidence even if the metadata alone exceeds the cap."""

    def __init__(self, tok, limit, docs=None):
        self.limit = limit
        self.docs = tokens(tok, product_texts()) if docs is None else docs
        self.prefix = tokens(tok, [" Known reviews: "])[0]
        self.cls, self.sep, self.pad = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

    def pair(self, q, row, known):
        limit = self.limit - 3
        meta = self.docs[row]
        room = limit - min(sum(map(len, q)), limit // 2)
        extra = []
        if known:
            quota = max(room // 2, room - len(meta))
            extra = [self.prefix, *prefixes(known, quota - len(self.prefix))]
        used = sum(map(len, extra))
        meta = meta[:room - used]
        query = prefixes(q, limit - len(meta) - used)
        return np.concatenate([[self.cls], *query, [self.sep], meta, *extra, [self.sep]])

    def __call__(self, batch):
        pairs = [self.pair(q, row, rev) for q, docs in batch for row, rev in docs]
        width = max(map(len, pairs))
        assert width <= self.limit
        ids = np.full((len(pairs), width), self.pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, p in enumerate(pairs):
            ids[i, :len(p)] = p
            mask[i, :len(p)] = 1
        return BatchEncoding(dict(input_ids=torch.from_numpy(ids), attention_mask=torch.from_numpy(mask)))
