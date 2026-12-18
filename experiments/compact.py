"""Export the minimal pre-matching inputs for offline notebook replay."""

import argparse
import random

import numpy as np
import torch

from src.config import ARTIFACT_DIR, RESULTS_DIR

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def export(name, keys, depth=None):
    dest = RESULTS_DIR / "replay" / "runs" / f"{name}.npz"
    src = ARTIFACT_DIR / "runs" / dest.name
    assert dest.resolve() != src.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with np.load(src, allow_pickle=False) as f:
        if "packed" in f:
            keys = keys + ["packed_idx", "packed", "orders", "temperature", "weight"]
            keys.extend(key for key in ("pass2", "adaptive") if key in f)
        rows = {key: f[key] for key in keys}
    if depth is not None:
        rows = {k: v[:, :depth] for k, v in rows.items()}
    if "idx" in rows:
        idx = rows["idx"]
        assert idx.dtype.kind in "iu" and 0 <= idx.min() <= idx.max() < 50000
        rows["idx"] = idx.astype(np.uint16)
    if not dest.exists():
        np.savez_compressed(dest, **rows)
    with np.load(dest, allow_pickle=False) as check:
        assert set(check.files) == set(rows)
        for key, value in rows.items():
            np.testing.assert_array_equal(check[key], value)
    print(dest.name, dest.stat().st_size, flush=True)


def compact(tag):
    export("stage1_train", ["idx", "scores"])
    export("stage1_v2_train", ["idx", "scores"])
    for split in ("val", "test"):
        export(f"stage1_{split}", ["idx", "scores"], depth=50)
        export(f"ce_{split}", ["idx", "ce"])
    for split in ("val", "sim", "test"):
        export(f"stage1_v2_{split}", ["idx", "qid"])
        keys = ["idx", "qid", "joint"]
        if split != "test":
            keys.append("fold")
        export(f"{tag}_{split}", keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    compact(parser.parse_args().tag)
