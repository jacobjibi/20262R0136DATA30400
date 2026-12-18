"""Training reviews as extra evidence about training products (experiments F4/F5).

The Kaggle A/B test in notebook 02 showed that about half of the test queries are
about one of the 20,000 training products (with new reviews). For those products
five other reviews are already known from train_gold.json. Reviews resemble
reviews much more than product metadata does, so they are used as a second
"document" per product:

* F4a  document expansion: append the known reviews to the product text.
* F4b  separate review index: BM25(query, known reviews of d), combined with the
       metadata score after per-query z-scoring; a product's review score only
       counts where it stands out (z above a threshold tau).
* F5   small prior bonus for products that have known reviews.

Validation queries are never about training products, so ``simulation_split``
recreates the test situation on the validation set. Used by 03_training_reviews.ipynb.
"""
import numpy as np

from .config import SEED
from .data import get_instances, gold_indices, load_catalog, product_text, review_texts
from .lexical import BM25Index


def known_records(instances, n_per_product=None, seed=SEED):
    """Keep the original review fields for time and rating comparisons."""
    rng = np.random.default_rng(seed)
    out = {}
    for r, t in zip(gold_indices(instances), instances):
        revs = t["reviews"]
        if n_per_product is not None:
            revs = [revs[j] for j in sorted(rng.choice(len(revs), n_per_product, replace=False))]
        out[int(r)] = revs
    return out


def known_reviews(instances, n_per_product: int | None = None, seed: int = SEED) -> dict[int, list[str]]:
    """catalog row -> cleaned reviews of that product from the given instances.

    ``n_per_product`` keeps a random subset of the reviews (used in the simulation so
    that every product with known reviews has equally many, as on the test set).
    """
    return {r: review_texts({"reviews": revs})
            for r, revs in known_records(instances, n_per_product, seed).items()}


def simulation_split(instances, n_known: int = 2, frac_known: float = 0.5, seed: int = SEED):
    """Mimic the test situation on held-out validation instances.

    For a random ``frac_known`` of the instances, ``n_known`` of the 5 reviews become
    "known training reviews" of the product. The query of *every* instance consists of
    the remaining 5 - n_known reviews, so both halves have equally long queries.

    Returns (query_texts, known_dict, has_known_mask).
    """
    queries, known, mask = simulation_records(instances, n_known, frac_known, seed)
    return ([" ".join(review_texts(t)) for t in queries],
            {r: review_texts({"reviews": revs}) for r, revs in known.items()}, mask)


def simulation_records(instances, n_known=2, frac_known=0.5, seed=SEED):
    """Disjoint raw records using notebook 03's exact random draws and order."""
    rng = np.random.default_rng(seed)
    gold = gold_indices(instances)
    mask = np.zeros(len(instances), dtype=bool)
    mask[rng.choice(len(instances), int(frac_known * len(instances)), replace=False)] = True
    queries, known = [], {}
    for i, inst in enumerate(instances):
        revs = inst["reviews"]
        perm = rng.permutation(len(revs))
        held, rest = sorted(perm[:n_known]), sorted(perm[n_known:])
        queries.append(dict(inst, reviews=[revs[j] for j in rest]))
        if mask[i]:
            known[int(gold[i])] = [revs[j] for j in held]
    return queries, known, mask


def evidence(split):
    """Raw query and product reviews. Standard validation and mining use metadata only."""
    if split == "sim":
        queries, held, _ = simulation_records(get_instances("val"))
        known = known_records(get_instances("train"), 2)
        assert known.keys().isdisjoint(held)
        return queries, {**known, **held}
    known = known_records(get_instances("train_full")) if split == "test" else {}
    return get_instances(split), known


def expanded_product_texts(known: dict[int, list[str]], title_repeat: int = 3) -> list[str]:
    """F4a: product metadata text, followed by the known reviews (if any)."""
    texts = []
    for i, item in enumerate(load_catalog()):
        t = product_text(item, title_repeat=title_repeat)
        if i in known:
            t = t + " " + " ".join(known[i])
        texts.append(t)
    return texts


class ReviewIndex:
    """F4b: BM25 over one 'review document' per product (its known reviews joined).

    ``score`` returns an (n_queries, n_catalog) matrix; products without known
    reviews score 0.
    """

    def __init__(self, analyzer, k1=1.2, b=0.75, qtf="log"):
        self.bm25 = BM25Index(analyzer, k1=k1, b=b, qtf=qtf)

    def fit(self, known: dict[int, list[str]]):
        self.n_catalog = len(load_catalog())
        self.rows = np.array(sorted(known), dtype=np.int64)
        self.bm25.fit([" ".join(known[r]) for r in self.rows])
        return self

    def set_params(self, k1, b):
        self.bm25.set_params(k1, b)

    def score(self, queries: list[str]) -> np.ndarray:
        out = np.zeros((len(queries), self.n_catalog), dtype=np.float32)
        out[:, self.rows] = self.bm25.score(queries)
        return out


def _zscore(s: np.ndarray) -> np.ndarray:
    """Per-query (row-wise) standardisation."""
    return (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-9)


def combine(s_meta: np.ndarray, s_rev: np.ndarray, rows: np.ndarray, lam: float,
            tau: float = 0.0, beta: float = 0.0) -> np.ndarray:
    """z(meta) + lam * max(0, z(rev) - tau) + beta * [has known reviews].

    z(rev) is computed only over the products that have known reviews (``rows``), so
    the review score of a product counts only where it stands out from the typical
    review match of this query. Plain max-normalisation gave the best-matching review
    document the full bonus even for queries that are not about a training product.
    """
    s = _zscore(s_meta)
    s[:, rows] += lam * np.maximum(_zscore(s_rev[:, rows]) - tau, 0.0) + beta
    return s


class Hybrid:
    """Metadata BM25 + review BM25 (+ prior); same ``score`` interface as BM25Index,
    so it plugs into ``lexical.run_search``."""

    def __init__(self, meta, rev: ReviewIndex, lam: float, tau: float = 0.0, beta: float = 0.0):
        self.meta, self.rev, self.lam, self.tau, self.beta = meta, rev, lam, tau, beta

    def score(self, queries: list[str]) -> np.ndarray:
        return combine(self.meta.score(queries), self.rev.score(queries), self.rev.rows,
                       self.lam, self.tau, self.beta)


def score_matrix(index, queries: list[str], chunk: int = 256) -> np.ndarray:
    """Dense (n_queries, n_catalog) score matrix, computed in chunks."""
    return np.concatenate([index.score(queries[i:i + chunk]).astype(np.float32)
                           for i in range(0, len(queries), chunk)])
