"""D2. Out-of-fold category probabilities from frozen C8 query and product vectors."""

import argparse
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.competition import save_grid
from experiments.v2_distill import paired_results
from src.cascade import category_fields
from src.data import get_instances, gold_indices, load_taxonomy
from src.finetune import MODEL_DIR
from src.large_inputs import RUNS, TAGS
from src.large_score import candidates
from src.retrieval import EMB_DIR
from src.stack import folds
from src.taxonomy import agreement
from src.train_reviews import evidence
from src.v2 import c8_emb
from src.v2_adapter import add_adapter
from src.v2_meta import labelled_views

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

PATH = MODEL_DIR / "c8_category.pt"


def labels(split):
    categories = {key: i for i, key in enumerate(load_taxonomy())}
    assert len(categories) == 500
    return torch.tensor([categories[t["category_path"]] for t in get_instances(split)])


def heads():
    return nn.ModuleList(nn.Linear(1024, 500) for _ in range(5))


def fit(smoke):
    x, y = torch.from_numpy(c8_emb("train_queries")), labels("train")
    assert x.shape == (18000, 1024) and len(y) == len(x)
    if not smoke and PATH.exists():
        raise FileExistsError(PATH)
    models = heads()
    start = time.monotonic()
    trace = []
    for k, (fit_ids, held) in enumerate(folds(len(x))):
        assert len(held) == 3600 and not np.intersect1d(fit_ids, held).size
        model = models[k]
        opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.02)
        ids = torch.from_numpy(fit_ids)
        losses = []
        for epoch in range(2 if smoke else 12):
            epoch_losses = []
            for block in ids[torch.randperm(len(ids))].split(512):
                loss = F.cross_entropy(model(32 * x[block]), y[block], label_smoothing=0.03)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                epoch_losses.append(loss.item())
            losses.append(np.mean(epoch_losses))
            trace.append(dict(fold=k, epoch=epoch + 1, mean_loss=losses[-1]))
        assert np.isfinite(losses).all() and losses[-1] < losses[0]
        with torch.no_grad():
            rate = (model(32 * x[held]).argmax(1) == y[held]).float().mean().item()
        print(
            "D2",
            k,
            losses[0],
            losses[-1],
            "held top1",
            rate,
            "seconds",
            time.monotonic() - start,
            flush=True,
        )
        if smoke:
            assert rate > 1 / 500
            return
    torch.save(models.state_dict(), PATH)
    save_grid("c8_category_loss", trace)


@torch.inference_mode()
def score():
    models = heads()
    models.load_state_dict(torch.load(PATH, map_location="cpu", weights_only=True), strict=True)
    assert all(torch.isfinite(p).all() for p in models.parameters())
    train = gold_indices(get_instances("train"))
    val = gold_indices(get_instances("val"))
    assert len(set(train)) == 18000 and set(train).isdisjoint(val)
    fold = np.full(len(train), -1, np.int32)
    for k, (fit_ids, held) in enumerate(folds(len(train))):
        assert (fold[held] == -1).all() and not np.intersect1d(train[fit_ids], train[held]).size
        fold[held] = k
    assert (fold >= 0).all()
    # One head for every product, so the ensemble size cannot reveal product membership.
    doc_fold = np.random.default_rng(42).integers(5, size=50000)
    doc_fold[train] = fold

    def probabilities(vectors, excluded=None):
        x = torch.from_numpy(vectors)
        out = torch.zeros(len(x), 500)
        for k, model in enumerate(models):
            rows = np.arange(len(x)) if excluded is None else np.flatnonzero(excluded == k)
            for part in torch.as_tensor(rows).split(2048):
                out[part] += model(32 * x[part]).softmax(1)
        if excluded is None:
            out /= 5
        torch.testing.assert_close(out.sum(1), torch.ones(len(x)))
        return out.numpy()

    products = c8_emb("products")
    post = dict(fold=fold, doc_fold=doc_fold, products=probabilities(products, doc_fold))
    for split in ("train", "val", "sim", "test"):
        key = split + "_queries"
        post[key] = probabilities(c8_emb(key), fold if split == "train" else None)
        if split in ("sim", "test"):
            with np.load(EMB_DIR / f"{TAGS['C8']}_{split}_known.npz") as f:
                docs, reviews = f["rows"], f["emb"]
            np.testing.assert_array_equal(docs, sorted(evidence(split)[1]))
            vectors = F.normalize(torch.from_numpy(products[docs] + reviews)).numpy()
            post[split + "_rows"] = docs
            post[split + "_expanded"] = probabilities(vectors, doc_fold[docs])
    np.savez(RUNS / "c8_category.npz", **post)
    rows = []
    for key, p in (
        ("train_queries", post["train_queries"]),
        ("train_products", post["products"][train]),
        ("val_queries", post["val_queries"]),
        ("sim_queries", post["sim_queries"]),
        ("val_products", post["products"][val]),
    ):
        y = labels("train" if key.startswith("train") else "val").numpy()
        hit = np.argsort(-p, axis=1, kind="stable")[:, :10] == y[:, None]
        rows.append(dict(view=key, n=len(y), top1=hit[:, 0].mean(), top10=hit.any(1).mean()))
        print(rows[-1], flush=True)
    save_grid("c8_category_accuracy", rows)
    for split in ("val", "sim", "test"):
        idx, qid = candidates(split)
        q = post[split + "_queries"]
        meta = agreement(q, post["products"], idx)
        expanded = meta
        if split != "val":
            docs = post["products"].copy()
            docs[post[split + "_rows"]] = post[split + "_expanded"]
            expanded = agreement(q, docs, idx)
        assert np.isfinite(meta).all() and np.isfinite(expanded).all()
        np.savez(RUNS / f"c8_category_{split}.npz", qid=qid, idx=idx, meta=meta, expanded=expanded)
        print(split, "category agreement", meta.shape, flush=True)


def compare():
    idx, qid, x, y, columns, cut = labelled_views(["BERT"])
    x, columns, _ = add_adapter("control", idx, qid, x, columns, cut)
    extra = category_fields(idx, qid)

    def variants():
        yield "matched", x
        replace = x.copy()
        replace[..., columns.index("category")] = extra[..., 0]
        yield "replace", replace
        del replace
        yield "meta", np.concatenate((x, extra[..., :1]), axis=-1)
        yield "both", np.concatenate((x, extra), axis=-1)

    save_grid("c8_category_rank", paired_results(idx, y, variants()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("smoke", "fit", "score", "compare"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.task in ("smoke", "fit"):
        fit(args.task == "smoke")
    elif args.task == "score":
        score()
    else:
        compare()
