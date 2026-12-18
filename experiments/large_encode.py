"""Encode C8 metadata, query views and the separate bank of known reviews."""

import argparse
import random
import time

import numpy as np
import torch

from src.finetune import BiEncoder, MODEL_DIR
from src.large_fit import device_check, encode_rows
from src.large_inputs import Corpus, TAGS
from src.retrieval import EMB_DIR

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


@torch.inference_mode()
def run(batch, smoke):
    device = device_check()
    corpus = Corpus("C8")
    tag = TAGS["C8"]
    model = BiEncoder(corpus.backbone)
    state = torch.load(MODEL_DIR / f"{tag}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.eval().to(device)
    EMB_DIR.mkdir(exist_ok=True, parents=True)

    def save(key, parts, limit, rows=None):
        path = EMB_DIR / f"{tag}_{key}.npz"
        if path.exists() and not smoke:
            raise FileExistsError(path)
        tic = time.monotonic()
        if smoke:
            parts = parts[:512]
        packed = [corpus.single(group, limit) for group in parts]
        values = (
            encode_rows(model, packed, corpus.tok.pad_token_id, batch, device).float().cpu().numpy()
        )
        elapsed = time.monotonic() - tic
        assert np.isfinite(values).all() and np.allclose(
            np.linalg.norm(values, axis=1), 1.0, atol=1e-4
        )
        print(key, values.shape, "seconds", elapsed, "rows/s", len(values) / elapsed, flush=True)
        if not smoke:
            np.savez(path, emb=values, **({"rows": rows} if rows is not None else {}))

    save("products", [[doc] for doc in corpus.docs], 512)
    for split in ("train", "val", "sim", "test"):
        q, known = corpus.split(split)
        save(split + "_queries", q, 768)
        if known:
            rows = np.array(sorted(known), np.int32)
            save(split + "_known", [known[i] for i in rows], 768, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["C8"])
    parser.add_argument("batch", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.batch, args.smoke)
