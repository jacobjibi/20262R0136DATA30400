"""Shared C8/E4/E5 inputs. Cache token IDs in catalog, train_full, test order."""

import numpy as np
import torch
from transformers import AutoTokenizer

from .aware import PairPacker, prefixes, tokens
from .config import ARTIFACT_DIR
from .data import get_instances, load_catalog, product_texts, review_texts
from .train_reviews import evidence

RUNS = ARTIFACT_DIR / "runs"
PRETRAINED = ARTIFACT_DIR / "pretrained"
NAMES = {
    "C8": "ModernBERT-large",
    "E5": "ModernBERT-large",
    "E5-meta": "ModernBERT-large",
    "E5-warm": "ModernBERT-large",
    "E7": "ModernBERT-large",
    "E4": "deberta-v3-large",
    "BERT": "bert-base-uncased",
}
TAGS = {
    "C8": "c8_mblarge",
    "E4": "e4_deberta_large",
    "E5": "e5_modernbert_large",
    "E5-meta": "e5_meta",
    "E5-warm": "e5_meta_warm",
    "E7": "e7_packed",
    "BERT": "bert_v2",
}


def cache_tokens(name):
    tok = AutoTokenizer.from_pretrained(PRETRAINED / NAMES[name], local_files_only=True)
    records = get_instances("train_full") + get_instances("test")
    assert len(records) == 39858 and all(len(t["reviews"]) == 5 for t in records)
    texts = product_texts() + [s for t in records for s in review_texts(t)]
    rows = tokens(tok, texts)
    sizes = np.asarray(list(map(len, rows)), np.int32)
    path = RUNS / f"{NAMES[name]}_tokens.npz"
    RUNS.mkdir(exist_ok=True, parents=True)
    np.savez(path, ids=np.concatenate(rows), sizes=sizes)
    print(path, len(rows), sizes.sum(), path.stat().st_size, flush=True)


class Corpus:
    def __init__(self, name):
        self.metadata_only = name in ("E5-meta", "E5-warm")
        self.backbone = PRETRAINED / NAMES[name]
        self.tok = AutoTokenizer.from_pretrained(self.backbone, local_files_only=True)
        with np.load(RUNS / f"{NAMES[name]}_tokens.npz") as f:
            sizes, ids = f["sizes"], f["ids"]
        assert sizes.sum() == len(ids)
        rows = np.split(ids, np.cumsum(sizes[:-1]))
        self.docs = rows[: len(load_catalog())]
        reviews = (
            r
            for split in ("train_full", "test")
            for t in get_instances(split)
            for r in t["reviews"]
        )
        self.review = {id(r): row for r, row in zip(reviews, rows[len(self.docs) :], strict=True)}
        assert len(self.review) == 5 * 39858

    def split(self, split):
        records, evidence_by_doc = evidence(split)
        q = [[self.review[id(r)] for r in t["reviews"]] for t in records]
        if self.metadata_only:
            return q, {}
        known = {doc: [self.review[id(r)] for r in revs] for doc, revs in evidence_by_doc.items()}
        assert {id(r) for group in q for r in group}.isdisjoint(
            id(r) for revs in known.values() for r in revs
        )
        return q, known

    def single(self, parts, limit):
        return np.concatenate(
            [[self.tok.cls_token_id], *prefixes(parts, limit - 2), [self.tok.sep_token_id]]
        )

    def packer(self, limit):
        return PairPacker(self.tok, limit, self.docs)


def pad(rows, pad_id, device):
    width = ((max(map(len, rows)) + 7) // 8) * 8
    ids = np.full((len(rows), width), pad_id, np.int64)
    mask = np.zeros_like(ids)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = row
        mask[i, : len(row)] = 1
    return torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device)
