"""Lexical retrieval: TF-IDF (P4a-style) and BM25 (Search-1 formula), experiments A1-A3.

BM25(q, d) = sum_{t in q} qw(t) * IDF(t) * f(t,d)(k1+1) / (f(t,d) + k1(1 - b + b|d|/avgdl))
IDF(t)     = log((N - n(t) + 0.5) / (n(t) + 0.5) + 1)

Implemented as a sparse document-term weight matrix W, so scoring a batch of
queries is a single sparse product Q @ W^T (the matrix view of an inverted index).

Used by 02_lexical_retrieval.ipynb.
"""
import re

import numpy as np
from sklearn.feature_extraction.text import (ENGLISH_STOP_WORDS,
                                             CountVectorizer, TfidfVectorizer)
from tqdm import tqdm

from .config import ARTIFACT_DIR, CAND_K
from .data import gold_indices, product_texts, query_text, review_texts
from .evaluate import evaluate_ranking, print_metrics

_TOKEN = re.compile(r"[a-z0-9]+")


class Analyzer:
    """lowercase -> alphanumeric tokens -> stopword removal -> (Snowball) stemming."""

    def __init__(self, stem: bool = True, stopwords: bool = True):
        self.stop = ENGLISH_STOP_WORDS if stopwords else frozenset()
        self.stemmer = None
        if stem:
            import Stemmer  # PyStemmer (C implementation of Snowball)

            self.stemmer = Stemmer.Stemmer("english")

    def __call__(self, text: str) -> list[str]:
        toks = [t for t in _TOKEN.findall(text.lower())
                if t not in self.stop and (len(t) > 1 or t.isdigit())]
        return self.stemmer.stemWords(toks) if self.stemmer else toks


# ---------------------------------------------------------------- indexes
class BM25Index:
    def __init__(self, analyzer, k1=1.2, b=0.75, qtf="count"):
        self.analyzer, self.k1, self.b, self.qtf = analyzer, k1, b, qtf

    def fit(self, docs: list[str]):
        self.vec = CountVectorizer(analyzer=self.analyzer, dtype=np.float32)
        self.counts = self.vec.fit_transform(docs).tocsr()
        n_docs = self.counts.shape[0]
        df = np.bincount(self.counts.indices, minlength=self.counts.shape[1])
        self.idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
        self.dl = np.asarray(self.counts.sum(axis=1)).ravel()
        self.set_params(self.k1, self.b)
        return self

    def set_params(self, k1, b):
        """Recompute the weight matrix for new k1/b without re-tokenizing."""
        self.k1, self.b = k1, b
        c = self.counts.copy()
        norm = k1 * (1 - b + b * self.dl / self.dl.mean())
        row_norm = np.repeat(norm, np.diff(c.indptr))
        tf = c.data
        c.data = (tf * (k1 + 1) / (tf + row_norm) * self.idf[c.indices]).astype(np.float32)
        self.WT = c.T.tocsr()  # vocab x docs

    def query_matrix(self, queries: list[str]):
        q = self.vec.transform(queries).tocsr()
        if self.qtf == "binary":
            q.data[:] = 1.0
        elif self.qtf == "log":
            q.data = 1.0 + np.log(q.data)
        return q

    def score(self, queries: list[str]) -> np.ndarray:
        return (self.query_matrix(queries) @ self.WT).toarray()


class TfidfIndex:
    """Cosine similarity of L2-normalised TF-IDF vectors (as in P4a)."""

    def __init__(self, analyzer, sublinear_tf=False):
        self.vec = TfidfVectorizer(analyzer=analyzer, sublinear_tf=sublinear_tf, dtype=np.float32)

    def fit(self, docs):
        self.DT = self.vec.fit_transform(docs).T.tocsr()
        return self

    def score(self, queries):
        return (self.vec.transform(queries) @ self.DT).toarray()


# ---------------------------------------------------------------- search
def topk(scores: np.ndarray, k: int):
    idx = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    s = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-s, axis=1)
    return np.take_along_axis(idx, order, 1).astype(np.int32), np.take_along_axis(s, order, 1)


def aggregate(scores: np.ndarray, n_rev: int, agg: str) -> np.ndarray:
    """Combine per-review score rows (n*n_rev, N) -> (n, N).

    Note: plain summation of BM25 over reviews equals BM25 of the concatenated
    query (BM25 is linear in query term counts), so 'sum' is not offered.
    """
    s = scores.reshape(-1, n_rev, scores.shape[1])
    if agg == "max":
        return s.max(axis=1)
    if agg == "norm_sum":  # each review contributes relative to its own best match
        return (s / (s.max(axis=2, keepdims=True) + 1e-9)).sum(axis=1)
    if agg == "rrf":
        out = np.zeros((s.shape[0], s.shape[2]), dtype=np.float32)
        for r in range(n_rev):
            idx, _ = topk(s[:, r], CAND_K)
            np.put_along_axis(out, idx, np.take_along_axis(out, idx, 1)
                              + 1.0 / (60 + np.arange(1, CAND_K + 1)), axis=1)
        return out
    raise ValueError(agg)


def run_search(index, instances, agg="concat", exclude=None, chunk=256, k=CAND_K):
    """Return top-k (idx, scores) without and with the train-product exclusion."""
    out = {"idx": [], "scores": [], "idx_excl": [], "scores_excl": []}
    for start in tqdm(range(0, len(instances), chunk), desc=f"search[{agg}]"):
        batch = instances[start:start + chunk]
        if agg == "concat":
            scores = index.score([query_text(t) for t in batch])
        else:
            revs = [r for t in batch for r in review_texts(t)]
            scores = aggregate(index.score(revs), len(batch[0]["reviews"]), agg)
        scores = scores.astype(np.float32)
        i, s = topk(scores, k)
        out["idx"].append(i); out["scores"].append(s)
        if exclude is not None:
            scores[:, exclude] = -np.inf
            i, s = topk(scores, k)
            out["idx_excl"].append(i); out["scores_excl"].append(s)
    return {key: np.concatenate(v) for key, v in out.items() if v}


def evaluate_run(run, instances, tag=""):
    gold = gold_indices(instances)
    m = evaluate_ranking(run["idx"], gold)
    if "idx_excl" in run:
        m.update(evaluate_ranking(run["idx_excl"], gold, ks=(10, 200), suffix="_excl"))
    print_metrics(tag, m)
    return m


def save_run(run, exp_id, split):
    path = ARTIFACT_DIR / "runs" / f"{exp_id}_{split}.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **run)
    return path


def build_index(method="bm25", k1=1.2, b=0.75, qtf="count", title_repeat=1,
                stem=True, stopwords=True, sublinear=False):
    """Build a TF-IDF or BM25 index over the full catalog."""
    analyzer = Analyzer(stem=stem, stopwords=stopwords)
    docs = product_texts(title_repeat=title_repeat)
    if method == "bm25":
        return BM25Index(analyzer, k1=k1, b=b, qtf=qtf).fit(docs)
    return TfidfIndex(analyzer, sublinear_tf=sublinear).fit(docs)
