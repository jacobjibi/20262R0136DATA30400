"""E4/E5 listwise training and throughput measurements on the 18k training partition."""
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

from src.aware import AwareGroups, PairPacker, review_tokens
from src.config import ARTIFACT_DIR
from src.data import get_instances, gold_indices, load_catalog
from src.finetune import MODEL_DIR, norm_title
from src.rerank import CrossEncoder, negative_pools, train_cross_encoder
from src.utils import get_device
from .baseline import RUNS
from .encode import MODERN

CONFIG = {"E4": (ARTIFACT_DIR / "pretrained/deberta-v3-base", 768),
          "E5": (MODERN, 1280)}


def run(name, batch, bench, checkpointing):
    device = get_device()
    backbone, limit = CONFIG[name]
    path = MODEL_DIR / f"{name}.pt"
    if not bench and path.exists():
        raise FileExistsError(path)
    data = get_instances("train")
    if bench:
        data = data[:50 * batch]
    source = "stage1_train" if bench else "stage1_v2_train"
    idx = np.load(RUNS / f"{source}.npz")["idx"][:len(data)]
    gold = gold_indices(data)
    titles = [norm_title(c["title"]) for c in load_catalog()]
    pools = negative_pools(idx, gold, titles, top=100)
    tok = AutoTokenizer.from_pretrained(backbone)
    ds = AwareGroups(review_tokens(tok, data), gold, pools, group_size=12)
    model = CrossEncoder(backbone).to(device)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    if checkpointing:
        model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    collator = PairPacker(tok, limit)
    print(name, "training", len(data), batch, limit, device)
    tic = time.perf_counter()
    losses = train_cross_encoder(model, ds, collator, device, epochs=1 if bench else 2,
                                 batch_size=batch, lr=1e-5)
    elapsed = time.perf_counter() - tic
    tag = f"{name}-b{batch}-gc{int(checkpointing)}" if bench else name
    np.savetxt(RUNS / f"{tag}_loss.csv", losses)
    print(tag, "batch", batch, "steps", len(losses), "seconds", elapsed, "loss", losses[0], losses[-1])
    assert np.isfinite(losses).all()
    if not bench:
        torch.save(model.cpu().state_dict(), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=CONFIG)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--checkpointing", action="store_true")
    cfg = parser.parse_args()
    run(cfg.name, cfg.batch, cfg.bench, cfg.checkpointing)
