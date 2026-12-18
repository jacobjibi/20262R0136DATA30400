"""Aggregate checks only. Keep the four files and all review text local."""
from collections import Counter
import time
import random
import numpy as np
import torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from src.data import get_instances, load_taxonomy, load_catalog, gold_indices, review_texts


if __name__ == "__main__":
    start = time.perf_counter()
    cats = load_taxonomy()
    assert len(set(cats)) == len(cats) == 500
    for name in ("train_full", "test"):
        data = get_instances(name)
        if name == "train_full":
            print("Train label counts", Counter(Counter(t["category_path"] for t in data).values()))
            print("Unique gold products", len(np.unique(gold_indices(data))))
            assert set(cats) == {t["category_path"] for t in data}
        print(name, len(data), Counter(len(t["reviews"]) for t in data))
        reviews = [r for t in data for r in t["reviews"]]
        for f in ("timestamp", "rating", "helpful_vote", "verified_purchase"):
            a = np.array([r[f] for r in reviews])
            print(f, a.dtype, len(np.unique(a)), "missing", sum(x is None for x in a))
            if a.dtype.kind in "bifu":
                print("   min, mean, max", a.min(), a.mean(), a.max())
                if f == "timestamp":
                    d = np.diff(a.reshape(-1, 5), axis=1)
                    print("   ordered", (d>=0).all(1).sum(), (d<=0).all(1).sum())
        lengths = np.array([len(" ".join(review_texts(t))) for t in data])
        print("query chars", np.quantile(lengths, [0, .5, .9, .99, 1]))
    for f in ("title", "store", "features", "description"):
        print(f, sum(not c.get(f) for c in load_catalog()), "empty")
    print("seconds", time.perf_counter() - start)
