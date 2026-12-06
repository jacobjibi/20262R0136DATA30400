"""Loading, cleaning and splitting the provided data.

Everything downstream works with integer indices into the catalog
(``doc_idx``) so that score matrices, candidate lists and embeddings
share the same row order.
"""
import html
import json
import re
from functools import lru_cache

import numpy as np

from .config import (CATALOG_PATH, N_VAL, SEED, SPLIT_PATH, TAXONOMY_PATH,
                     TEST_PATH, TRAIN_PATH)

_TAG = re.compile(r"<[^>]+>")
_VIDEO = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_URL = re.compile(r"https?://\S+")
_WS = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    """Remove HTML tags/entities, video placeholders and URLs; collapse whitespace."""
    if not text:
        return ""
    text = _VIDEO.sub(" ", text)
    text = _URL.sub(" ", text)
    text = html.unescape(html.unescape(text))  # some entities are double-encoded
    text = _TAG.sub(" ", text)
    return _WS.sub(" ", text).strip()


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def load_catalog():
    return _load_json(CATALOG_PATH)


@lru_cache(maxsize=None)
def load_train():
    return _load_json(TRAIN_PATH)


@lru_cache(maxsize=None)
def load_test():
    return _load_json(TEST_PATH)


def load_taxonomy() -> list[str]:
    with open(TAXONOMY_PATH, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


@lru_cache(maxsize=None)
def item_index() -> tuple[list[str], dict[str, int]]:
    """Catalog item ids in file order and the id -> row index map."""
    ids = [c["item_id"] for c in load_catalog()]
    return ids, {iid: i for i, iid in enumerate(ids)}


# ---------------------------------------------------------------- texts
def product_text(item: dict, title_repeat: int = 1,
                 fields=("title", "store", "features", "description")) -> str:
    """Concatenate metadata fields; the title can be repeated to up-weight it."""
    parts = []
    for f in fields:
        val = clean_text(item.get(f))
        if not val:
            continue
        if f == "title":
            parts.extend([val] * title_repeat)
        elif f == "store":
            parts.append(f"Store: {val}")
        else:
            parts.append(val)
    return " ".join(parts)


def product_texts(**kw) -> list[str]:
    return [product_text(c, **kw) for c in load_catalog()]


def review_texts(instance: dict) -> list[str]:
    """The five cleaned reviews of one instance (the review title is already the text prefix)."""
    return [clean_text(r["text"]) for r in instance["reviews"]]


def query_text(instance: dict, sep: str = " ") -> str:
    """All five reviews joined into one query."""
    return sep.join(review_texts(instance))


# ---------------------------------------------------------------- split
def make_split(force: bool = False) -> dict:
    """Stratified (by category) hold-out of N_VAL training instances.

    Saved to artifacts/splits.json so every experiment uses the same split.
    """
    if SPLIT_PATH.exists() and not force:
        return _load_json(SPLIT_PATH)
    from sklearn.model_selection import train_test_split

    train = load_train()
    qids = [t["query_id"] for t in train]
    cats = [t["category_path"] for t in train]
    tr_q, va_q = train_test_split(qids, test_size=N_VAL, random_state=SEED, stratify=cats)
    split = {"train": sorted(tr_q), "val": sorted(va_q)}
    with open(SPLIT_PATH, "w") as f:
        json.dump(split, f)
    return split


def get_instances(split_name: str) -> list[dict]:
    """'train' / 'val' (from the hold-out split), 'train_full' or 'test'."""
    if split_name == "test":
        return load_test()
    train = load_train()
    if split_name == "train_full":
        return train
    keep = set(make_split()[split_name])
    return [t for t in train if t["query_id"] in keep]


def gold_indices(instances: list[dict]) -> np.ndarray:
    _, id2idx = item_index()
    return np.array([id2idx[t["item_id"]] for t in instances], dtype=np.int64)


def excluded_indices(split_name: str) -> np.ndarray:
    """Catalog rows that cannot be the answer under the 'test products are not
    training products' hypothesis (experiment F1).

    * test : all 20k products that appear in train_gold.json
    * val  : only the products of the 18k training part (validation products
             must stay in the pool, exactly like unseen test products)
    """
    src = "train_full" if split_name == "test" else "train"
    return gold_indices(get_instances(src))
