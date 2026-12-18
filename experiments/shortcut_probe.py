"""Aggregate-only diagnostic for the retired E4 and first-epoch E5 models."""

import random
import time

import numpy as np
import torch

from experiments.competition import save_grid
from src.finetune import MODEL_DIR
from src.large_fit import CONFIG, device_check
from src.large_inputs import Corpus, TAGS, pad
from src.large_score import candidates
from src.rerank import CrossEncoder

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


@torch.inference_mode()
def probe(name, idx, device):
    corpus = Corpus(name)
    queries, docs = corpus.split("test")
    suffix = "_epoch1" if name == "E5" else ""
    path = MODEL_DIR / (TAGS[name] + suffix + ".pt")
    model = CrossEncoder(corpus.backbone)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    model.eval().to(device)
    pack = corpus.packer(CONFIG[name][3])
    assert len(docs) == 20000 and all(len(v) == 5 for v in docs.values())
    assert len(idx) == 64 and all(len(q) == 5 for q in queries[:64])
    samples = {"known": [], "unknown": [], "known_without_evidence": []}
    for q, ids in zip(queries[:64], idx, strict=True):
        known = [d for d in ids if d in docs][:3]
        unknown = [d for d in ids if d not in docs][:3]
        assert len(known) == len(unknown) == 3
        samples["known"].extend(pack.pair(q, d, docs[d]) for d in known)
        samples["unknown"].extend(pack.pair(q, d, []) for d in unknown)
        samples["known_without_evidence"].extend(pack.pair(q, d, []) for d in known)
    started = time.monotonic()
    scores = {}
    batch = 32 if name == "E4" else 64
    for key, rows in samples.items():
        parts = []
        for i in range(0, len(rows), batch):
            ids, mask = pad(rows[i : i + batch], pack.pad, device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                parts.append(model(ids, mask).float().cpu().numpy())
        scores[key] = np.concatenate(parts).reshape(64, 3)
        assert np.isfinite(scores[key]).all()
    print(name, "scoring seconds", time.monotonic() - started, flush=True)
    scores["evidence_delta"] = scores["known"] - scores["known_without_evidence"]
    scores["status_delta"] = scores["known"] - scores["unknown"]
    for key, values in scores.items():
        row = dict(
            model=path.stem,
            group=key,
            n=values.size,
            mean=float(values.mean()),
            sd=float(values.std()),
            positive_query_means=int((values.mean(1) > 0).sum()),
        )
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    device = device_check()
    idx = candidates("test")[0][:64]
    save_grid("legacy_shortcut", [r for name in ("E4", "E5") for r in probe(name, idx, device)])
