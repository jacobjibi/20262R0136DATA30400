"""Generate missing C5/C6/C8 embedding caches with frozen project weights."""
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
from src.finetune import MODEL_DIR, BiEncoder, encode
from src.retrieval import DENSE, EMB_DIR
from src.train_reviews import evidence
from src.utils import get_device
from .bert import BERT

MODERN = ARTIFACT_DIR / "pretrained/ModernBERT-base"
CONFIG = {"C5": (BERT, "biencoder_best.pt", 384, 256),
          "C6": (BERT, "biencoder2_best.pt", 512, 384),
          "C8": (MODERN, "C8.pt", 768, 512)}


def cache_embeddings(name, splits):
    start = time.perf_counter()
    device = get_device()
    backbone, checkpoint, max_q, max_d = CONFIG[name]
    model = BiEncoder(backbone)
    model.load_state_dict(torch.load(MODEL_DIR / checkpoint, weights_only=True, map_location="cpu"))
    model.eval().to(device)
    tok = AutoTokenizer.from_pretrained(backbone)
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    for split in splits:
        key = "products" if split == "products" else f"{split}_queries"
        path = EMB_DIR / f"{DENSE[name]}_{key}.npz"
        if path.exists():
            continue
        if split == "products":
            texts = product_texts()
        else:
            texts = [query_text(t) for t in evidence(split)[0]]
        values = encode(model, tok, texts, device, max_d if split == "products" else max_q,
                        batch_size=64, desc=f"{name} {split}")
        assert np.isfinite(values).all() and np.allclose(np.linalg.norm(values.astype(np.float32), axis=1), 1, atol=0.005)
        np.savez(path, emb=values)
        print(name, split, values.shape, "cumulative seconds", time.perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=CONFIG)
    parser.add_argument("splits", nargs="*", default=["products", "val", "sim", "train", "test"])
    args = parser.parse_args()
    cache_embeddings(args.name, args.splits)
