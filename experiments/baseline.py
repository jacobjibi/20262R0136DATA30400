"""Reproduce E3-hub without touching the original CSV. Run with python -m experiments.baseline."""
import hashlib
import time
import random
import numpy as np
import torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from src.config import ARTIFACT_DIR
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import fuse_scores, hub_correct
from src.submit import write_submission

RUNS = ARTIFACT_DIR / "runs"
E3_SHA = "ef8ff68c53e9a651162939a60769497eba6daf1e6c1b2ec50cadae61a66665f1"


def original(split):
    with np.load(RUNS / f"stage1_{split}.npz") as st, np.load(RUNS / f"ce_{split}.npz") as ce:
        idx = ce["idx"]
        assert np.array_equal(idx, st["idx"][:, :50])
        return idx, st["scores"][:, :50], ce["ce"]


def population():
    with np.load(RUNS / "stage1_train.npz") as st:
        return st["idx"], st["scores"]


def replay():
    idx, first, ce = original("val")
    ranked, _ = hub_correct(idx, fuse_scores(first, ce, 0.5), population=population())
    metrics = evaluate_ranking(ranked, gold_indices(get_instances("val")), ks=(10, 50))
    assert metrics["R@10"] == 0.7115
    idx, first, ce = original("test")
    ranked, _ = hub_correct(idx, fuse_scores(first, ce, 0.5))
    path = write_submission(ranked, "E3-lock")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == E3_SHA
    return metrics, E3_SHA


if __name__ == "__main__":
    start = time.perf_counter()
    print(replay(), time.perf_counter() - start)
