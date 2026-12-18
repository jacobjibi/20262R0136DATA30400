"""E3b. Score only the pairs absent from E3, keeping the original 50 scores."""
import argparse
import time
import random
import numpy as np
import torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from transformers import AutoTokenizer

from src.config import ARTIFACT_DIR
from src.data import product_texts, query_text
from src.finetune import MODEL_DIR
from src.rerank import CrossEncoder, score_candidates
from src.retrieval import retrieve
from src.train_reviews import evidence
from src.utils import get_device
from .baseline import RUNS, original

BERT = ARTIFACT_DIR / "pretrained/bert-base-uncased"


def load_bert(device):
    model = CrossEncoder(BERT)
    model.load_state_dict(torch.load(MODEL_DIR / "cross_encoder.pt", map_location="cpu", weights_only=True))
    return model.eval().to(device), AutoTokenizer.from_pretrained(BERT)


def simulation_pool():
    path = RUNS / "stage1_sim.npz"
    if not path.exists():
        cand, scores = retrieve("sim", {"base": 1, "C6": 1.5}, k=100)
        np.savez(path, idx=cand, scores=scores)
    return np.load(path)["idx"]


def score(split, batch, bench=False):
    device = get_device()
    model, tok = load_bert(device)
    docs = product_texts()
    queries = [query_text(t) for t in evidence(split)[0]]
    if split == "sim":
        cand = simulation_pool()
        ce = np.empty((len(cand), 0), dtype=np.float32)
    else:
        cand = np.load(RUNS / f"stage1_{split}.npz")["idx"]
        prev, _, ce = original(split)
        assert np.array_equal(cand[:, :50], prev)
    if bench:
        rows = np.arange(batch)
        before = time.perf_counter()
        check = score_candidates(model, tok, queries[:batch], docs, prev[rows], device, batch_size=batch)
        elapsed = time.perf_counter() - before
        assert np.isfinite(check).all()
        print(dict(batch=batch, steps=50, seconds=elapsed, pairs_per_second=check.size/elapsed,
                   pearson=np.corrcoef(ce[rows].ravel(), check.ravel())[0, 1],
                   mae=np.abs(check - ce[rows]).mean()))
        return
    start = time.perf_counter()
    parts = []
    for i in range(0, len(cand), 500):
        path = RUNS / f"E3b_{split}_{i}.npz"
        ids = cand[i:i+500, ce.shape[1]:100]
        if not path.exists():
            values = score_candidates(model, tok, queries[i:i+500], docs, ids, device,
                                      batch_size=batch, desc=f"{split} {i}")
            assert np.isfinite(values).all()
            np.savez(path, idx=ids, ce=values)
        with np.load(path) as part:
            assert np.array_equal(part["idx"], ids)
            parts.append(part["ce"])
        print(i + len(ids), "queries done in", time.perf_counter() - start)
    np.savez_compressed(RUNS / f"E3b_{split}.npz", idx=cand, ce=np.hstack([ce, np.vstack(parts)]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["val", "sim", "test"])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    if args.bench and args.split == "sim":
        parser.error("benchmark requires saved E3 scores")
    score(args.split, args.batch, args.bench)
