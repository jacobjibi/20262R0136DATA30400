"""Write and validate a Kaggle submission (same checks as dummy_baseline.ipynb)."""
import csv
from pathlib import Path

import numpy as np

from .config import STUDENT_ID, SUBMISSION_DIR, TOP_K
from .data import item_index, load_test


def write_submission(ranked_idx: np.ndarray, exp_id: str, filename: str | None = None) -> Path:
    """ranked_idx: (n_test, >=10) catalog row indices, best first, in test-file order."""
    ids, _ = item_index()
    test = load_test()
    assert ranked_idx.shape[0] == len(test), "one row per test instance, in file order"
    out_dir = SUBMISSION_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (filename or f"{STUDENT_ID}_final.csv")

    fields = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for inst, row in zip(test, ranked_idx):
            top = [ids[i] for i in row[:TOP_K]]
            assert len(set(top)) == TOP_K, f"duplicate ids for {inst['query_id']}"
            w.writerow([inst["query_id"], *top])

    # re-read and validate like the dummy baseline does
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    id_set = set(ids)
    assert [r["query_id"] for r in rows] == [t["query_id"] for t in test]
    for r in rows:
        pred = [r[f"item_id_{k}"] for k in range(1, TOP_K + 1)]
        assert len(set(pred)) == TOP_K and all(p in id_set for p in pred)
    print(f"[submit] wrote {len(rows):,} rows -> {path}")
    return path
