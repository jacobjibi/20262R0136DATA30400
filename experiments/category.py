"""D1 classifier and agreement ablations, fit only on the training partition."""
import time
import random
import numpy as np
import torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

from src.data import get_instances, gold_indices, load_taxonomy
from src.evaluate import evaluate_ranking
from src.finetune import MODEL_DIR
from src.fusion import rank_by, zrows
from src.taxonomy import agreement, fit_category, probabilities
from src.utils import set_seed
from .baseline import RUNS
from .competition import save_grid


def run():
    torch.set_num_threads(4)
    val = get_instances("val")
    paths = {path: i for i, path in enumerate(load_taxonomy())}
    y = np.array([paths[t["category_path"]] for t in val])
    gold = gold_indices(val)
    rows = []
    for use_graph in (False, True):
        start = time.perf_counter()
        set_seed(42)
        name = "D1" if use_graph else "D1-plain"
        model, losses = fit_category(use_graph)
        assert np.isfinite(losses).all()
        post = {key: probabilities(model, key) for key in ("products", "val_queries", "sim_queries", "test_queries")}
        np.savez(RUNS / f"{name}.npz", **post)
        torch.save(model.state_dict(), MODEL_DIR / f"{name}.pt")
        np.savetxt(RUNS / f"{name}_loss.csv", losses)
        for key in ("val_queries", "sim_queries", "products"):
            p = post[key][gold] if key == "products" else post[key]
            correct = p.argsort(axis=1)[:, -1:-11:-1] == y[:, None]
            print(name, key, "top1", correct[:, 0].mean(), "top10", correct.any(1).mean())
        with np.load(RUNS / "stage1_val.npz") as st:
            idx, scores = st["idx"], st["scores"]
        same = agreement(post["val_queries"], post["products"], idx)
        for weight in (0, 0.025, 0.05, 0.1, 0.2, 0.5, 1, None):
            s = same if weight is None else zrows(scores) + weight * zrows(same)
            rows.append(dict(model=name, weight="only" if weight is None else weight,
                             **evaluate_ranking(rank_by(idx, s), gold, (10, 50, 100))))
        print(name, "loss", losses[0], losses[-1], "steps", len(losses), "seconds", time.perf_counter() - start)
        save_grid("D1", rows)


if __name__ == "__main__":
    run()
