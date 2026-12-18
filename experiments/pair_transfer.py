"""Probe metadata-only pair initialization on held-out groups without gradient updates."""

import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.competition import save_grid
from src.aware import MetaGroups
from src.data import get_instances, gold_indices, load_catalog
from src.finetune import BiEncoder, MODEL_DIR, norm_title
from src.large_fit import device_check
from src.large_inputs import Corpus, TAGS, pad
from src.large_score import candidates
from src.packed import PackedRanker, SinglePacker
from src.rerank import negative_pools
from src.v2 import c8_emb

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


@torch.inference_mode()
def probe(trained=None):
    if trained is None:
        device = device_check()
        corpus = Corpus("E5-warm")
    else:
        model, corpus, device = trained
    idx, _ = candidates("val")
    q, known = corpus.split("val")
    gold = gold_indices(get_instances("val"))
    titles = [norm_title(c["title"]) for c in load_catalog()]
    pool = negative_pools(idx, gold, titles, top=100)
    sample = np.random.default_rng(42).permutation(len(idx))[:256]
    assert not known and set(gold).isdisjoint(gold_indices(get_instances("train")))
    sampler = MetaGroups(q, gold, pool, group_size=12)
    draws = [sampler[i] for i in sample]
    pack = SinglePacker(corpus)
    tokens = [pack.pair(a, d, k) for a, b in draws for d, k in b]
    ids = np.asarray([[i for i, _ in docs] for _, docs in draws])
    assert np.array_equal(ids[:, 0], gold[sample]) and len(tokens) == 3072
    assert max(len(t) for t, _ in tokens) <= 1024
    results = []

    def report(name, scores, elapsed):
        x = torch.as_tensor(scores).float().reshape(-1, 12)
        assert x.shape == (256, 12) and torch.isfinite(x).all()
        labels = torch.zeros(len(x), dtype=torch.long)
        row = dict(
            model=name,
            groups=len(x),
            seconds=elapsed,
            strict_top1=(x[:, 0] > x[:, 1:].amax(1)).float().mean().item(),
            pair_win=(x[:, :1] > x[:, 1:]).float().mean().item(),
            loss=F.cross_entropy(x, labels, label_smoothing=0.05).item(),
        )
        print(row, flush=True)
        results.append(row)

    # The control uses the archived five-review vectors. Pair models use the sampled three or five.
    if trained is None:
        dense = c8_emb("val_queries")[sample]
        docs = c8_emb("products")[ids]
        report("C8-separate-five", 20 * (dense[:, None] * docs).sum(-1), "")
    for name in ("C8", "E7") if trained is None else ("E5-warm",):
        if trained is None:
            model = (BiEncoder if name == "C8" else PackedRanker)(corpus.backbone)
            state = torch.load(
                MODEL_DIR / f"{TAGS[name]}.pt", map_location="cpu", weights_only=True
            )
            model.load_state_dict(state, strict=True)
            del state
            model.eval().to(device)
        assert not model.training
        parts = []
        start = time.monotonic()
        for offset in range(0, len(tokens), 48):
            seq, cut = zip(*tokens[offset : offset + 48])
            words, mask = pad(seq, corpus.tok.pad_token_id, device)
            pos = torch.tensor(cut, device=device)[:, None]
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                if name != "C8":
                    out = model(words, mask, pos)[:, 0]
                else:
                    h = model.bert(input_ids=words, attention_mask=mask).last_hidden_state.float()
                    before = torch.arange(words.shape[1], device=device) < pos
                    left = (h * before[..., None]).sum(1)
                    right = (h * ((~before) & mask.bool())[..., None]).sum(1)
                    out = 20 * (F.normalize(left, dim=-1) * F.normalize(right, dim=-1)).sum(-1)
            parts.append(out.cpu())
        report(name + "-single", torch.cat(parts), time.monotonic() - start)
        del model
    save_grid("pair_transfer" if trained is None else "pair_transfer_warm", results)


if __name__ == "__main__":
    probe()
