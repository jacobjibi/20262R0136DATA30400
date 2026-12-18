"""C8. Symmetric contrastive training with BM25 and hybrid hard negatives."""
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

from src.data import get_instances, gold_indices, product_texts
from src.finetune import MODEL_DIR, BiEncoder, Collator, PairDataset, hard_negative_pool, train
from src.utils import get_device
from .baseline import RUNS
from .encode import MODERN


def mixed_pool(examples):
    full = get_instances("train_full")
    rows = {t["query_id"]: i for i, t in enumerate(full)}
    bm = np.load(RUNS / "bm25best_train_full.npz")["idx"][[rows[t["query_id"]] for t in examples], :25]
    hybrid = np.load(RUNS / "stage1_train.npz")["idx"][:len(examples), :25]
    return hard_negative_pool(np.hstack([bm, hybrid]), gold_indices(examples), top=50)


def run(batch, bench, checkpointing):
    device = get_device()
    path = MODEL_DIR / "C8.pt"
    if not bench and path.exists():
        raise FileExistsError(path)
    data = get_instances("train")
    if bench:
        data = data[:50 * batch]
    ds = PairDataset(data, gold_indices(data), mixed_pool(data), augment=True)
    model = BiEncoder(MODERN).to(device)
    if checkpointing:
        model.bert.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    collator = Collator(AutoTokenizer.from_pretrained(MODERN), product_texts(), 768, 512)
    start = time.perf_counter()

    def snapshot(epoch, losses):
        assert np.isfinite(losses).all()
        if epoch < 3:
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, MODEL_DIR / f"C8-e{epoch}.pt")
            np.savetxt(RUNS / f"C8-e{epoch}_loss.csv", losses)
        print("epoch", epoch, "seconds", time.perf_counter() - start, "last loss", losses[-1])

    losses = train(model, ds, collator, "listwise", device, epochs=1 if bench else 3,
                   batch_size=batch, lr=2e-5, symmetric=True, epoch_done=None if bench else snapshot)
    seconds = time.perf_counter() - start
    assert np.isfinite(losses).all()
    tag = f"C8-b{batch}-gc{int(checkpointing)}" if bench else "C8"
    np.savetxt(RUNS / f"{tag}_loss.csv", losses)
    print(tag, "batch", batch, "steps", len(losses), "seconds", seconds, "loss", losses[0], losses[-1])
    if not bench:
        torch.save(model.cpu().state_dict(), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--checkpointing", action="store_true")
    cfg = parser.parse_args()
    run(cfg.batch, cfg.bench, cfg.checkpointing)
