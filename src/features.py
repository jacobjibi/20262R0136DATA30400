"""E6 signals. Rows follow a fixed retrieval pool, with no gold or category IDs as inputs."""
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import ARTIFACT_DIR
from .data import clean_text, load_catalog, product_texts, query_text, review_texts
from .fusion import capped_sinkhorn, claims, softmax_rows, zrows
from .lexical import Analyzer
from .retrieval import FIELDS, matrix
from .taxonomy import agreement
from .train_reviews import evidence

RUNS = ARTIFACT_DIR / "runs"
DIGITS = re.compile(r"\d+(?:[.]\d+)?")
DIMENSIONS = re.compile(r'(?<!\w)(\d+(?:[.]\d+)?)\s*(inches|inch|in\b|"|cm\b|mm\b|ft\b|oz\b|lbs?\b|ml\b)')
MODEL = re.compile(r"\b(?=[a-z0-9]*\d)(?=[a-z0-9]*[a-z])[a-z0-9]+\b")


def normalized(text):
    return " " + " ".join(re.findall("[a-z0-9]+", text.lower())) + " "


def numbers(text):
    text = text.lower()
    dims = {(n, "in" if u in ('"', "inch", "inches") else u.removesuffix("s"))
            for n, u in DIMENSIONS.findall(text)}
    return set(DIGITS.findall(text)), dims, set(MODEL.findall(text))


def character_scores(queries, idx):
    # Hyphenated model codes and spelling variants survive character matching.
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_df=0.25,
                          sublinear_tf=True, dtype=np.float32)
    docs = vec.fit_transform(product_texts(fields=("title", "store"))).tocsr()
    out = np.empty(idx.shape, np.float32)
    lookup = np.zeros(docs.shape[1], np.float32)
    for i in range(0, len(queries), 256):
        block = vec.transform(queries[i:i+256]).tocsr()
        for j in range(block.shape[0]):
            sl = slice(block.indptr[j], block.indptr[j+1])
            terms = block.indices[sl]
            lookup[terms] = block.data[sl]
            out[i+j] = docs[idx[i+j]] @ lookup
            lookup[terms] = 0
    return out


def overlaps(queries, records, idx):
    analyzer = Analyzer()
    catalog = load_catalog()
    meta = product_texts()
    titles = [set(analyzer(clean_text(c.get("title")))) for c in catalog]
    tokens = [set(analyzer(t)) for t in meta]
    stores = [normalized(clean_text(c.get("store"))) for c in catalog]
    facts = [numbers(t) for t in meta]
    df = Counter(term for terms in tokens for term in terms)
    idf = {term: np.log((len(meta) + 1) / (count + 1)) for term, count in df.items()}
    keys = ("store_exact", "numbers", "dimensions", "models", "title_fraction", "title_idf",
            "rare_idf", "repeat_idf", "reviews_title", "reviews_meta", "review_fraction",
            "length_ratio", "meta_length", "title_length", "query_length")
    result = np.empty((*idx.shape, len(keys)), dtype=np.float32)
    for i, ids in enumerate(idx):
        revs = [set(analyzer(r)) for r in review_texts(records[i])]
        terms = Counter(t for rev in revs for t in rev if t in idf)
        repeated = {t: idf[t] * (count - 1) for t, count in terms.items() if count > 1}
        rare = [{t for t in rev if idf.get(t, 0) >= 4} for rev in revs]
        query = queries[i]
        q = normalized(query)
        num, dim, model = numbers(query)
        for j, d in enumerate(ids):
            title = titles[d]
            shared = title.intersection(terms.keys())
            match = tokens[d].intersection(terms.keys())
            digits, dimensions, models = facts[d]
            hit = sum(not r.isdisjoint(tokens[d]) for r in rare)
            result[i, j] = (
                len(stores[d]) > 3 and stores[d] in q,
                len(num & digits), len(dim & dimensions), len(model & models),
                len(shared) / max(len(title), 1), sum(idf[t] for t in shared),
                max((idf[t] for t in match), default=0), sum(repeated.get(t, 0) for t in match),
                sum(not r.isdisjoint(title) for r in revs), hit, hit / len(revs),
                len(query) / (1 + len(meta[d])), len(meta[d]), len(title), len(query))
    return dict(zip(keys, np.moveaxis(result, -1, 0)))


def known_consistency(records, known, idx):
    """Only disjoint product evidence is visible. Leave missing comparisons as NaN."""
    keys = ("days_mean", "days_nearest", "days_farthest", "time_overlap", "rating_distance",
            "rating_dispersion", "verified_gap", "helpful_gap")
    result = np.full((*idx.shape, len(keys)), np.nan, np.float32)
    if known:
        rows = np.array(sorted(known))
        pos = np.full(len(load_catalog()), -1, int)
        pos[rows] = np.arange(len(rows))
        i, j = np.nonzero(pos[idx] >= 0)
        d = pos[idx[i, j]]
        def field(name):
            a = np.array([[r[name] for r in t["reviews"]] for t in records], np.float64)
            b = np.array([[r[name] for r in known[row]] for row in rows], np.float64)
            return a[i], b[d]
        a, b = field("timestamp")
        days = np.abs(a[:, :, None] - b[:, None, :]) / 86400000
        result[i, j, 0] = days.mean((1, 2))
        result[i, j, 1] = days.min(2).mean(1)
        result[i, j, 2] = days.max((1, 2))
        result[i, j, 3] = (a.max(1) >= b.min(1)) & (b.max(1) >= a.min(1))
        a, b = field("rating")
        result[i, j, 4] = np.abs(a.mean(1) - b.mean(1))
        result[i, j, 5] = np.abs(a.std(1) - b.std(1))
        for col, name in enumerate(("verified_purchase", "helpful_vote"), 6):
            a, b = field(name)
            if name == "helpful_vote":
                a, b = np.log1p(a), np.log1p(b)
            result[i, j, col] = np.abs(a.mean(1) - b.mean(1))
    return dict(zip(keys, np.moveaxis(result, -1, 0)))


def lexical_features(split, idx):
    records, known = evidence(split)
    q = [query_text(t) for t in records]
    x = overlaps(q, records, idx)
    x["char"] = character_scores(q, idx)
    x.update(known_consistency(records, known, idx))
    x["has_known"] = np.isin(idx, list(known)).astype(np.float32)
    for field in ("meta", *FIELDS, "known", "expanded"):
        if not known and field in ("known", "expanded"):
            x[field] = np.zeros_like(idx, np.float32) if field == "known" else x["meta"]
        else:
            x[field] = np.take_along_axis(matrix(split, field), idx, 1)
    with np.load(RUNS / "D1.npz") as post:
        x["category"] = agreement(post[f"{split}_queries"], post["products"], idx)
    return x


def relative(x, key, values):
    x[key] = values
    x[key + "_z"] = zrows(values)
    x[key + "_rank"] = np.argsort(np.argsort(-values, kind="stable"), kind="stable") + 1
    x[key + "_prob"] = softmax_rows(values, 1)
    x[key + "_gap"] = values - values.max(1, keepdims=True)


def competition(idx, scores, extra):
    """The extra population has no evaluation labels and contributes predictions only."""
    p = softmax_rows(scores, 1)
    if extra is None:
        ids, mass = idx, p
    else:
        ids = np.vstack([idx, extra[0]])
        mass = np.vstack([p, softmax_rows(extra[1], 1)])
    col = claims(ids, mass)[idx]
    capped = capped_sinkhorn(ids, mass, cap=1, steps=5)[:len(idx)]
    return dict(claim=col, others=col-p, capped=capped, pressure=np.log(p/capped),
                corrected=np.log(p)-0.75*np.log(np.maximum(col, 0.1)))


def column_features(idx, split, extra_idx, fields):
    """Measure how strongly other queries want each item, separately per retriever."""
    def combined(key):
        values = np.take_along_axis(matrix(split, key), idx, 1)
        if extra_idx is not None:
            values = np.vstack([values, np.take_along_axis(matrix("train", key), extra_idx, 1)])
        return values
    return rival_stats(idx, extra_idx, ((key, combined(key)) for key in fields))


def rival_stats(idx, extra_idx, signals):
    out = {}
    ids = idx if extra_idx is None else np.vstack([idx, extra_idx])
    for key, values in signals:
        p = softmax_rows(values, 1)
        total = claims(ids, p)
        peak = np.zeros_like(total)
        np.maximum.at(peak, ids, p)
        own = p[:len(idx)]
        out[key + "_competition"] = total[idx] - own
        out[key + "_share"] = own / total[idx]
        out[key + "_peak_ratio"] = own / peak[idx]
        out[key + "_hub"] = np.log(own) - 0.75*np.log(np.maximum(0.1, total[idx]))
    out["appearances"] = np.bincount(ids.ravel(), minlength=len(load_catalog()))[idx]
    return out


def review_agreement(split, idx):
    """Compare review vocabularies with product-specific review evidence, if available."""
    from sklearn.feature_extraction.text import CountVectorizer

    names = ("known_tfidf", "known_repeated", "known_coverage", "known_unique", "known_q_fraction")
    result = np.full((*idx.shape, len(names)), np.nan, np.float32)
    records, known = evidence(split)
    if known:
        rows = np.array(sorted(known))
        pos = np.full(len(load_catalog()), -1, int)
        pos[rows] = np.arange(len(rows))
        analyzer = Analyzer()
        revs = [review_texts({"reviews": known[r]}) for r in rows]
        qrevs = [review_texts(t) for t in records]
        # Count independent reviews that use a term rather than raw occurrences.
        vectorizer = CountVectorizer(analyzer=analyzer, binary=True, dtype=np.float32)
        d = vectorizer.fit_transform([r for group in revs for r in group]).tocsr()
        q = vectorizer.transform([r for group in qrevs for r in group]).tocsr()
        from scipy.sparse import csr_matrix
        def pool(x, n):
            m = x.shape[0]
            reduce = csr_matrix((np.ones(m, np.float32), (np.arange(m)//n, np.arange(m))))
            return (reduce @ x).tocsr()
        dp = pool(d, len(revs[0]))
        qp = pool(q, len(qrevs[0]))
        idf = np.log((len(rows)+1)/(1+np.bincount(dp.indices, minlength=dp.shape[1]))).astype(np.float32)
        weights = dp.multiply(idf).tocsr()
        qweights = qp.multiply(idf).tocsr()
        dn = np.sqrt(np.asarray(weights.multiply(weights).sum(axis=1)).ravel())
        qn = np.sqrt(np.asarray(qweights.multiply(qweights).sum(axis=1)).ravel())
        rare = (dp > 0).multiply((idf >= 4).astype(np.float32)).tocsr()
        for i, ids in enumerate(idx):
            keep = np.flatnonzero(pos[ids] >= 0)
            if not len(keep):
                continue
            j = pos[ids[keep]]
            product = weights[j]
            term_hit = product @ qweights[i:i+1].T
            result[i, keep, 0] = term_hit.toarray().ravel() / np.maximum(dn[j]*qn[i], 1e-8)
            repeats = (dp[j] >= 2).multiply(idf).tocsr() @ (qp[i:i+1] >= 2).T
            result[i, keep, 1] = repeats.toarray().ravel()
            n = len(qrevs[i])
            per_review = rare[j] @ q[i*n:(i+1)*n].T
            result[i, keep, 2] = (per_review.toarray() > 0).mean(1)
            shared = rare[j] @ (qp[i:i+1] > 0).T
            result[i, keep, 3] = shared.toarray().ravel()
            result[i, keep, 4] = (product @ (qp[i:i+1] > 0).T).toarray().ravel() / max(float(qweights[i:i+1].sum()), 1e-8)
    return dict(zip(names, np.moveaxis(result, -1, 0)))
