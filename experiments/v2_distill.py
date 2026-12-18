"""C9. Fit a small residual map on frozen C8 query vectors with listwise soft targets."""

import argparse
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.competition import save_grid
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.finetune import MODEL_DIR
from src.fusion import rank_by, softmax_rows, zrows
from src.large_inputs import RUNS
from src.large_score import candidates
from src.stack import competitors, cross_fit
from src.train_reviews import simulation_records
from src.v2 import c8_emb, catalog_rank
from src.v2_adapter import adapt, adapter_features
from src.v2_matching import constrained, floored
from src.v2_meta import base_fusion, labelled_views, scores, VIEWS

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def training_data(name):
    idx, qid = candidates("train")
    gold = gold_indices(get_instances("train"))
    assert len(gold) == len(set(gold)) == 18000
    missing = ~(idx == gold[:, None]).any(1)
    idx[missing, -1] = gold[missing]
    target = (idx == gold[:, None]).astype(np.float32)
    assert (target.sum(1) == 1).all()
    if name == "control":
        return tuple(map(torch.from_numpy, (c8_emb("train_queries"), idx.astype(np.int64), target)))
    test, test_ids, x = scores("blind" if name == "blind" else "test", ["BERT"])
    if name == "blind":
        assert not x["known"].any() and np.isnan(x["review_cos_z"]).all()
    held = {r["query_id"] for r in get_instances("val")}
    assert len(test) == 19858 and held.isdisjoint(qid) and held.isdisjoint(test_ids)
    teacher = floored(test, base_fusion(x, ["BERT"]))
    soft = softmax_rows(teacher, 0.75).astype(np.float32)
    np.testing.assert_allclose(soft.sum(1), 1, atol=1e-6)
    assert (soft > 0).all()
    print(
        "C9",
        len(gold),
        "supervised,",
        missing.sum(),
        "insertions,",
        len(test),
        "unlabelled",
        flush=True,
    )
    query = np.vstack([c8_emb("train_queries"), c8_emb("test_queries")])
    return tuple(
        map(
            torch.from_numpy,
            (query, np.vstack([idx, test]).astype(np.int64), np.vstack([target, soft])),
        )
    )


def fit(data, docs, name, smoke):
    distill = name != "control"
    q, idx, target = data
    layer = nn.Linear(q.shape[1], q.shape[1], bias=False)
    nn.init.zeros_(layer.weight)
    torch.testing.assert_close(adapt(layer, q[:8]), q[:8])
    opt = torch.optim.AdamW(layer.parameters(), lr=2e-4, weight_decay=0.01)
    rng = np.random.default_rng(42)
    losses = []
    seen = 0
    start = time.monotonic()
    for epoch in range(1 if smoke else 3):
        labels = np.array_split(rng.permutation(18000), 150)
        unlabelled = np.array_split(18000 + rng.permutation(19858), 150)
        for i in range(12 if smoke else 150):
            step = 0 if smoke else i
            batch = labels[step]
            if distill:
                batch = np.concatenate([batch, unlabelled[step]])
            student = adapt(layer, q[batch])
            logits = torch.bmm(docs[idx[batch]], student.unsqueeze(-1)).squeeze(-1) / 0.05
            loss = F.kl_div(F.log_softmax(logits, dim=1), target[batch], reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(layer.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            seen += len(batch)
            losses.append(loss.item())
        print(
            "distill", distill, "epoch", epoch + 1, "mean loss", np.mean(losses[-150:]), flush=True
        )
    elapsed = time.monotonic() - start
    assert np.isfinite(losses).all() and torch.isfinite(layer.weight).all()
    print(
        "KL",
        distill,
        "rows",
        seen,
        "seconds",
        elapsed,
        "rows/s",
        seen / elapsed,
        "first_last",
        losses[0],
        losses[-1],
        flush=True,
    )
    if smoke:
        assert np.mean(losses[-2:]) < np.mean(losses[:2])
    else:
        stem = "c9_" + name
        path = MODEL_DIR / f"{stem}.pt"
        if path.exists():
            raise FileExistsError(path)
        torch.save(layer.state_dict(), path)
        np.savetxt(RUNS / f"{stem}_loss.csv", losses, header="loss", comments="")
        check = nn.Linear(q.shape[1], q.shape[1], bias=False)
        check.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
        np.testing.assert_array_equal(check.weight.detach().numpy(), layer.weight.detach().numpy())
    return layer.eval()


@torch.inference_mode()
def evaluate(name, layer, docs):
    records = get_instances("val")
    gold, mask = gold_indices(records), simulation_records(records)[2]
    extra = competitors("stage1_v2")
    for split in ("val", "sim"):
        idx, qid = candidates(split)
        q = adapt(layer, torch.from_numpy(c8_emb(split + "_queries")))
        ranks, blocks = [], []
        for start in range(0, len(q), 128):
            sl = slice(start, start + 128)
            full = (q[sl] @ docs.T).numpy()
            ranks.append(catalog_rank(full, gold[sl]))
            blocks.append(np.take_along_axis(full, idx[sl], 1))
        rank, pred = np.concatenate(ranks), np.vstack(blocks)
        assert pred.shape == idx.shape and np.isfinite(pred).all()
        np.savez(RUNS / f"c9_{name}_{split}.npz", qid=qid, idx=idx, scores=pred, ranks=rank)
        yield dict(
            split=split,
            variant=name,
            kind="catalog",
            weight="",
            **{
                "R@10": (rank <= 10).mean(),
                "MRR@10": np.where(rank <= 10, 1 / rank, 0).mean(),
                "R@100": (rank <= 100).mean(),
            },
            known=(rank[mask] <= 10).mean() if split == "sim" else "",
            unknown=(rank[~mask] <= 10).mean() if split == "sim" else "",
        )
        with np.load(RUNS / f"stage1_v2_{split}.npz") as f:
            change = zrows(pred) - zrows(f["C8"])
        with np.load(RUNS / f"e6_bertv2_{split}.npz") as f:
            assert np.array_equal(idx, f["idx"]) and np.array_equal(qid, f["qid"])
            for kind in ("raw", "joint"):
                base = zrows(f[kind])
                for w in (0, 0.25, 0.5, 1):
                    score = base + w * change
                    if kind == "joint":
                        score, _ = constrained(idx, score, extra, 0.75, 1, 30)
                    ranked = rank_by(idx, score)
                    hit = (ranked[:, :10] == gold[:, None]).any(1)
                    yield dict(
                        split=split,
                        variant=name,
                        kind=kind,
                        weight=w,
                        **evaluate_ranking(ranked, gold, (10, 100)),
                        known=hit[mask].mean() if split == "sim" else "",
                        unknown=hit[~mask].mean() if split == "sim" else "",
                    )


def paired_results(idx, y, variants):
    """Compare feature additions against a matched fit on the same worker."""

    def predictions():
        for name, inputs in variants:
            logits, folds = cross_fit(inputs, y)
            assert np.array_equal(np.bincount(folds), [400] * 5)
            yield name, logits, inputs.shape[-1]

    return paired_predictions(idx, predictions())


def paired_predictions(idx, predictions):
    val = get_instances("val")
    gold, mask = gold_indices(val), simulation_records(val)[2]
    extra = competitors("stage1_v2")
    rows, reference = [], {}
    for name, logits, count in predictions:
        for i, split in enumerate(VIEWS):
            p, peak = constrained(idx[:, i], logits[:, i], extra, 0.75, 1, 30)
            ranked = rank_by(idx[:, i], p)
            hit = (ranked[:, :10] == gold[:, None]).any(1)
            if name == "matched":
                reference[split] = hit
            change = hit.astype(int) - reference[split].astype(int)
            rows.append(
                dict(
                    split=split,
                    variant=name,
                    features=count,
                    **evaluate_ranking(ranked, gold, (10, 50, 100)),
                    known=hit[mask].mean() if split == "sim" else "",
                    unknown=hit[~mask].mean() if split == "sim" else "",
                    peak=peak,
                    gained=int((change > 0).sum()),
                    lost=int((change < 0).sum()),
                    paired_se=change.std(ddof=1) / np.sqrt(len(change)),
                )
            )
            print(name, split, hit.mean(), flush=True)
    return rows


def rank(encoders, adapter):
    idx, qid, x, y, columns, _ = labelled_views(encoders)

    def variants():
        yield "matched", x
        for name in ("control", adapter):
            added, _ = adapter_features(name, idx, qid, x, columns)
            assert added.shape == (*idx.shape, 10)
            yield name, np.concatenate([x, added], axis=-1)

    rows = paired_results(idx, y, variants())
    save_grid(
        "c9_rank_" + "_".join(encoders).lower() + ("_blind" if adapter == "blind" else ""), rows
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rank", nargs="+", choices=("BERT", "E4", "E5-warm"))
    parser.add_argument("--adapter", choices=("control", "kl", "blind"), default="blind")
    args = parser.parse_args()
    if args.rank:
        assert args.adapter != "control"
        rank(args.rank, args.adapter)
    else:
        data = training_data(args.adapter)
        docs = torch.from_numpy(c8_emb("products"))
        layer = fit(data, docs, args.adapter, args.smoke)
        if not args.smoke:
            save_grid("c9_" + args.adapter, list(evaluate(args.adapter, layer, docs)))
