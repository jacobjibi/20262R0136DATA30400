"""Final fusion: reranker score fusion and hub correction across queries (experiments E3, F3).

* ``fuse_scores``: within each query's top-K candidates, z(stage-1 score) + alpha * z(cross-encoder).
* ``hub_correct``: dual-softmax correction across queries. Every product is the answer of at most
  one query (20,000 training queries, 20,000 distinct products), but generic "hub" products rank
  high for many queries. Per query, p(d|q) = softmax(z(score) / T) over its candidates; per product,
  c(d) = sum of p(d|q') over all queries; the new score is log p(d|q) - beta * log c(d).
  It uses only the queries themselves (the test reviews may be used, see the task PDF).

Used by 08_final_pipeline.ipynb.
"""
import numpy as np

N_PRODUCTS = 50_000


def zrows(x: np.ndarray) -> np.ndarray:
    """Standardise each row (one query's candidate scores)."""
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def softmax_rows(scores: np.ndarray, T: float) -> np.ndarray:
    e = np.exp(zrows(scores) / T)
    return e / e.sum(1, keepdims=True)


def fuse_scores(stage1: np.ndarray, ce: np.ndarray, alpha: float) -> np.ndarray:
    """z(stage 1) + alpha * z(cross-encoder), both standardised within the query's candidates."""
    return zrows(stage1) + alpha * zrows(ce)


def claims(cand, p):
    """Total probability mass assigned to each catalog product."""
    return np.bincount(cand.ravel(), weights=p.ravel(), minlength=N_PRODUCTS)


def capped_sinkhorn(cand, p, cap=1.0, steps=5, beta=1.0):
    """Return row probabilities after one-sided column scaling and row renormalisation.

    Include competitors in cand and p before calling. The final row normalisation can
    leave residual column excess at finite steps, especially for infeasible caps.
    """
    if cap <= 0 or steps < 1:
        raise ValueError("cap and steps must be positive")
    for _ in range(steps):
        scale = np.maximum(1.0, claims(cand, p) / cap) ** beta
        p = p / scale[cand]
        p /= p.sum(axis=1, keepdims=True)
    return p


def hub_correct(cand: np.ndarray, scores: np.ndarray, T: float = 1.0, beta: float = 0.75,
                population: tuple[np.ndarray, np.ndarray] | None = None, tau: float = 0.0):
    """Re-rank every query's candidates with the dual-softmax hub correction.

    cand, scores: (n_queries, K) candidate rows and their scores.
    population: optional extra (cand, scores) of other queries that compete for the same products
    but are not re-ranked (used on the validation set, whose 2,000 queries alone are too few).
    tau: floor on column mass. At 1, only overloaded columns are penalised.
    Returns (ranked candidates, corrected scores sorted in the same order).
    """
    cand = np.asarray(cand, dtype=np.int64)
    p = softmax_rows(scores, T)
    claimed = claims(cand, p)
    if population is not None:
        claimed += claims(population[0], softmax_rows(population[1], T))
    s = np.log(p) - beta * np.log(np.maximum(tau, claimed[cand]))
    order = np.argsort(-s, axis=1, kind="stable")
    return np.take_along_axis(cand, order, 1), np.take_along_axis(s, order, 1)


def rank_by(cand: np.ndarray, scores: np.ndarray) -> np.ndarray:
    return np.take_along_axis(cand, np.argsort(-scores, axis=1, kind="stable"), 1)
