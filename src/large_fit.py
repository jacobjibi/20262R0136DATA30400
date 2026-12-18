"""Large encoders, native PyTorch. Each optimizer step uses one full listwise batch."""

import math
import re
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel
from torch.utils.checkpoint import checkpoint
from transformers import get_cosine_schedule_with_warmup

from .aware import AwareGroups, MetaGroups
from .data import get_instances, gold_indices, load_catalog
from .finetune import BiEncoder, MODEL_DIR, ltr_loss, norm_title
from .large_inputs import Corpus, RUNS, TAGS, pad
from .packed import ListPacker, PackedGroups, PackedRanker, SinglePacker, WIDTH
from .rerank import CrossEncoder, negative_pools

# epochs, queries per step, peak learning rate, max pair/query tokens
CONFIG = {
    "C8": (4, 128, 2e-5, 768),
    "E4": (2, 8, 1.2e-5, 768),
    "E5": (2, 8, 1.2e-5, 1536),
    "E5-meta": (2, 8, 1.2e-5, 1024),
    "E5-warm": (2, 8, 8e-6, 1024),
    "E7": (2, 8, 1.2e-5, 2048),
}


def device_check():
    if not torch.cuda.is_available():
        return "cpu"
    assert torch.cuda.is_bf16_supported()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        t = torch.ones((2, 16, 128, 64), device="cuda", dtype=torch.bfloat16)
        assert torch.isfinite(F.scaled_dot_product_attention(t, t, t)).all()
    print(
        "CUDA bf16 Flash SDPA probe passed",
        torch.__version__,
        torch.version.cuda,
        torch.cuda.get_device_name(),
        flush=True,
    )
    return "cuda"


def document_ids(positives, sampled):
    used = set(positives)
    assert len(used) == len(positives)
    return list(positives) + list(dict.fromkeys(i for i in sampled if i not in used))


def layer_rates(model, lr):
    n = model.model.config.num_hidden_layers
    groups = {}
    for key, p in model.named_parameters():
        if not p.requires_grad:
            continue
        block = re.search(r"\.layers?\.(\d+)\.", key)
        depth = n - 1 - int(block[1]) if block else n if "embeddings" in key else 0
        groups.setdefault(depth, []).append(p)
    assert 0 in groups and 1 <= max(groups) <= n
    print("LLRD", len(groups), "rates", lr * 0.95 ** max(groups), lr, flush=True)
    return [dict(params=params, lr=lr * 0.95**depth) for depth, params in groups.items()]


def contrastive_batch(corpus, reviews, gold, pools, indices, rng):
    query = []
    for i in indices:
        order = rng.permutation(5)[: rng.integers(2, 6)]
        query.append(corpus.single([reviews[i][r] for r in order], 768))
    negatives = [rng.choice(pools[i]) for i in indices if len(pools[i])]
    ids = document_ids(gold[indices], negatives)
    return query, [corpus.single([corpus.docs[i]], 512) for i in ids]


def encode_rows(model, rows, pad_id, micro, device):
    # Recompute microbatches in backward. The loss still sees every in-batch negative.
    order = np.argsort([-len(row) for row in rows], kind="stable")
    parts = []
    for i in range(0, len(rows), micro):
        x = pad([rows[j] for j in order[i : i + micro]], pad_id, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            if model.training:
                parts.append(checkpoint(model, *x, use_reentrant=False))
            else:
                parts.append(model(*x))
    return torch.cat(parts)[torch.as_tensor(np.argsort(order), device=device)]


def train(name, micro, smoke_steps=0, pilot=False, tail=0, sample=None):
    from experiments.c8 import mixed_pool

    assert 1 <= micro <= CONFIG[name][1] and smoke_steps >= 0
    assert not pilot or (smoke_steps and name in ("E4", "E5"))
    assert not tail or (name == "E4" and 0 < tail < 24)
    assert sample is None or (name == "E4" and not pilot and 0 < sample <= 18000)
    start = time.monotonic()
    device = device_check()
    epochs, batch, lr, limit = CONFIG[name]
    tag = TAGS[name]
    target = MODEL_DIR / f"{tag}.pt"
    last = MODEL_DIR / f"{tag}_last.pt"
    MODEL_DIR.mkdir(exist_ok=True, parents=True)
    if not smoke_steps and (target.exists() or last.exists()):
        raise FileExistsError(target if target.exists() else last)
    corpus = Corpus(name)
    records = get_instances("train")
    gold = gold_indices(records)
    reviews, known = corpus.split("train")
    assert len(records) == len(set(gold)) == 18000 and not known
    assert set(gold).isdisjoint(gold_indices(get_instances("val")))
    rng = np.random.default_rng(42)
    selected = np.arange(len(records))
    if sample is not None:
        # Subsample only the query draws. Negatives retain access to all training products.
        selected = rng.choice(selected, sample, replace=False)
        assert len(np.unique(selected)) == sample
        print("sample", len(selected), "of", len(records), flush=True)
    if name == "C8":
        pools = mixed_pool(records)
        model = BiEncoder(corpus.backbone)

        def draw(indices):
            return contrastive_batch(corpus, reviews, gold, pools, indices, rng)
    else:
        with np.load(RUNS / ("stage1_train.npz" if pilot else "stage1_v2_train.npz")) as st:
            idx = st["idx"]
            if not pilot:
                assert np.array_equal(st["qid"], [t["query_id"] for t in records])
        assert idx.shape == (18000, 50 if pilot else 100)
        titles = [norm_title(c["title"]) for c in load_catalog()]
        pools = negative_pools(idx, gold, titles, top=100)
        width = WIDTH if name == "E7" else 12
        assert min(map(len, pools)) >= width - 1
        if name == "E7":
            groups = PackedGroups(reviews, gold, [p[: width - 1] for p in pools], group_size=width)
            pack = ListPacker(corpus, limit)
            model = PackedRanker(corpus.backbone, initialize=True)
        elif name == "E5-warm":
            groups = MetaGroups(reviews, gold, pools, group_size=width)
            pack = SinglePacker(corpus, limit)
            model = PackedRanker(corpus.backbone)
            path = MODEL_DIR / f"{TAGS['E7']}.pt"
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True), strict=True
            )
        else:
            sampler = MetaGroups if name == "E5-meta" else AwareGroups
            groups = sampler(reviews, gold, pools, group_size=width)
            pack = corpus.packer(limit)
            model = CrossEncoder(corpus.backbone)
        if tail:
            trunk = model.model.deberta
            trunk.requires_grad_(False)
            for layer in trunk.encoder.layer[-tail:]:
                layer.requires_grad_(True)
            print(
                "trainable parameters",
                sum(p.numel() for p in model.parameters() if p.requires_grad),
            )
        if name == "E4":
            model.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        def draw(indices):
            drawn = [groups[i] for i in indices]
            if corpus.metadata_only:
                assert all(
                    len(q) in (3, 5) and len(docs) == 12 and all(not revs for _, revs in docs)
                    for q, docs in drawn
                )
            return drawn

    assert all(p.dtype == torch.float32 for p in model.parameters())
    model.to(device).train()
    if tail and sample is not None:
        # Keep dropout off in the frozen feature extractor of the budgeted E4 run.
        trunk.eval()
        for layer in trunk.encoder.layer[-tail:]:
            layer.train()
    config = (model.bert if name == "C8" else model.model).config
    if corpus.metadata_only:
        assert config.num_hidden_layers == 28 and all(p.requires_grad for p in model.parameters())
    print(
        "model",
        config.model_type,
        "attention",
        config._attn_implementation,
        "parameters",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    regularized = name != "C8" and not pilot
    params = layer_rates(model, lr) if regularized else model.parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=device == "cuda")
    steps = smoke_steps or epochs * math.ceil(len(selected) / batch)
    average_at = {round(steps * f) for f in (0.75, 0.875, 1)} if regularized else set()
    averaged = None
    warmup = max(1, int(steps * 0.1))
    schedule = get_cosine_schedule_with_warmup(opt, warmup, steps)
    print(
        "ready",
        name,
        "setup_seconds",
        time.monotonic() - start,
        "batch",
        batch,
        "micro",
        micro,
        "steps",
        steps,
        "warmup",
        warmup,
        "lr",
        lr,
        flush=True,
    )
    losses = []
    groups_seen = 0
    timed = time.monotonic()
    for epoch in range(1, (1 if smoke_steps else epochs) + 1):
        order = rng.permutation(selected)
        for offset in range(0, len(order), batch):
            ids = order[offset : offset + batch]
            if not smoke_steps or not losses:
                data = draw(ids)
            opt.zero_grad(set_to_none=True)
            if name == "C8":
                q, docs = [
                    encode_rows(model, rows, corpus.tok.pad_token_id, micro, device)
                    for rows in data
                ]
                loss = ltr_loss("listwise", q, docs, symmetric=True)
                loss.backward()
                value = loss.item()
            else:
                value = 0.0
                for j in range(0, len(data), micro):
                    b = pack(data[j : j + micro]).to(device)
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                        scores = model(**b).reshape(-1, width)
                    labels = torch.zeros(len(scores), device=device, dtype=torch.long)
                    loss = F.cross_entropy(
                        scores, labels, reduction="sum", label_smoothing=0.05 if regularized else 0
                    ) / len(data)
                    loss.backward()
                    value += loss.item()
            assert math.isfinite(value)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            losses.append(value)
            if len(losses) in average_at:
                if averaged is None:
                    averaged = AveragedModel(model)
                averaged.update_parameters(model)
                print("averaged update", len(losses), flush=True)
            groups_seen += len(ids)
            if (
                name == "E5-warm"
                and not smoke_steps
                and len(losses) % 750 == 0
                and len(losses) < steps
            ):
                # Keep the last complete optimizer step if a long-running kernel is interrupted.
                recovery = RUNS / f"{tag}_recovery.pt"
                partial = recovery.with_suffix(".partial")
                torch.save(
                    dict(
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        schedule=schedule.state_dict(),
                        losses=losses,
                        averaged=None if averaged is None else averaged.state_dict(),
                        epoch=epoch,
                        order=torch.from_numpy(order),
                        offset=offset + len(ids),
                        sampler=groups.rng.bit_generator.state,
                        shuffle=rng.bit_generator.state,
                        cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                    ),
                    partial,
                )
                partial.replace(recovery)
                print("recovery update", len(losses), flush=True)
            if device == "cuda" and (smoke_steps or len(losses) % 100 == 0 or len(losses) == steps):
                torch.cuda.synchronize()
            if smoke_steps or len(losses) % 100 == 0 or len(losses) == steps:
                elapsed = time.monotonic() - timed
                print(
                    "step",
                    len(losses),
                    "loss",
                    value,
                    "mean_recent",
                    float(np.mean(losses[-50:])),
                    "groups/s",
                    groups_seen / elapsed,
                    "elapsed",
                    elapsed,
                    flush=True,
                )
            if len(losses) == steps:
                break
        if not smoke_steps:
            np.savetxt(RUNS / f"{tag}_loss.csv", losses, header="loss", comments="")
            if epoch < epochs:
                path = MODEL_DIR / f"{tag}_epoch{epoch}.pt"
                if path.exists():
                    raise FileExistsError(path)
                torch.save(model.state_dict(), path)
    elapsed = time.monotonic() - timed
    print(
        "total",
        groups_seen,
        "seconds",
        elapsed,
        "groups/s",
        groups_seen / elapsed,
        "first_last",
        losses[0],
        losses[-1],
        "peak_gib",
        torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0,
        flush=True,
    )
    assert len(losses) == steps and np.isfinite(losses).all()
    if regularized:
        assert averaged.n_averaged.item() == len(average_at)
        assert all(torch.isfinite(p).all() for p in averaged.parameters())
    if smoke_steps:
        assert np.mean(losses[-2:]) < np.mean(losses[:2]), "fixed-batch loss did not decrease"
        print("smoke finite and decreasing", flush=True)
        return
    if averaged is not None:
        torch.save(model.cpu().state_dict(), last)
        model = averaged.module
    torch.save(model.cpu().state_dict(), target)
    print(target, target.stat().st_size, "wall", time.monotonic() - start, flush=True)
