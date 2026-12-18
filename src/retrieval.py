"""A4/C8 catalog-wide scores. Persist each expensive matrix once, in query order."""
import time
import numpy as np

from .config import ARTIFACT_DIR
from .data import clean_text, get_instances, load_catalog, product_texts, query_text, review_texts
from .dense import EMB_DIR, normalize, zscore
from .lexical import Analyzer, BM25Index, topk
from .train_reviews import evidence, expanded_product_texts

CACHE = ARTIFACT_DIR / "retrieval"
FIELDS = ("title", "store", "features", "description")
DENSE = {"C5": "ft", "C6": "ft2", "C8": "C8"}


def matrix(split, name):
    return np.load(CACHE / f"{split}_{name}.npy", mmap_mode="r")


def write_scores(split, name, n, score_batch):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{split}_{name}.npy"
    if path.exists():
        return
    start = time.perf_counter()
    pending = path.with_suffix(".partial")
    out = np.lib.format.open_memmap(pending, mode="w+", shape=(n, len(load_catalog())), dtype=np.float32)
    for i in range(0, n, 256):
        sl = slice(i, i + 256)
        x = score_batch(sl)
        assert np.isfinite(x).all()
        out[sl] = x
    out.flush()
    pending.rename(path)
    print(split, name, time.perf_counter() - start, "s scoring")


def build_lexical(split, include_known=True):
    queries, known = evidence(split) if include_known else (get_instances(split), {})
    q = [query_text(t) for t in queries]
    known = {r: review_texts({"reviews": reviews}) for r, reviews in known.items()}
    for field in ("meta", *FIELDS, "known", "expanded"):
        if not known and field in ("known", "expanded"):
            continue
        if (CACHE / f"{split}_{field}.npy").exists():
            continue
        start = time.perf_counter()
        if field == "meta":
            docs, k, b = product_texts(title_repeat=3), 8, 1
        elif field == "expanded":
            docs, k, b = expanded_product_texts(known), 5, 1
        elif field == "known":
            docs = [" ".join(known.get(i, [])) for i in range(len(load_catalog()))]
            k, b = 3, 0.8
        else:
            docs = [clean_text(c.get(field)) for c in load_catalog()]
            k, b = (2, 0.6) if field in ("title", "store") else (4, 0.85)
        index = BM25Index(Analyzer(), k1=k, b=b, qtf="log").fit(docs)
        if field == "known":
            # Average length over the products with evidence, not 50k including empty rows.
            index.dl[index.dl == 0] = index.dl[index.dl > 0].mean()
            index.set_params(k, b)
        write_scores(split, field, len(q), lambda sl: index.score(q[sl]))
        print(split, field, time.perf_counter() - start, "s including fit")
        del index, docs


def embedding(model, name):
    with np.load(EMB_DIR / f"{DENSE[model]}_{name}.npz") as f:
        return normalize(f["emb"])


def build_dense(split, models):
    for model in models:
        if (CACHE / f"{split}_{model}.npy").exists():
            continue
        q = embedding(model, f"{split}_queries")
        p = embedding(model, "products").T
        write_scores(split, model, len(q), lambda sl: q[sl] @ p)


def batches(split, dense=(), include_known=True):
    """Yield the raw fields and normalised full-catalog ranking signals in chunks."""
    has_reviews = include_known and split in ("sim", "test")
    names = ["meta", *FIELDS, *dense]
    if has_reviews:
        names += ["known", "expanded"]
    matrices = {key: matrix(split, key) for key in names}
    for i in range(0, len(matrices["meta"]), 256):
        sl = slice(i, i + 256)
        x = {name: m[sl] for name, m in matrices.items()}
        fields = 3 * x["title"] + x["store"] + 1.5 * x["features"] + x["description"]
        if has_reviews:
            fields += 2 * x["known"]
        x["fields"] = fields
        x["base"] = x.get("expanded", x["meta"])
        yield sl, x


def retrieve(split, weights, k=200):
    dense = [model for model in DENSE if model in weights]
    idx, scores = [], []
    for _, x in batches(split, dense):
        s = sum(w * zscore(x[key]) for key, w in weights.items() if w)
        ii, ss = topk(s, k)
        idx.append(ii)
        scores.append(ss)
    return np.vstack(idx), np.vstack(scores)
