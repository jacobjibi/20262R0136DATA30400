"""Does retaining the ranker's between-query confidence help constrained ranking?"""

import argparse
import random

import numpy as np
import torch

from experiments.competition import save_grid
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import rank_by, softmax_rows
from src.large_inputs import RUNS
from src.stack import competitors
from src.train_reviews import simulation_records
from src.v2_matching import constrained, project

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def distribution(values, temperature, pooled):
    if not pooled:
        return softmax_rows(values, temperature)
    spread = values.std(1, keepdims=True)
    scale = (1 - pooled) * spread + pooled * np.median(spread)
    w = np.exp((values - values.max(1, keepdims=True)) / (temperature * scale))
    return w / w.sum(1, keepdims=True)


def compare(tag):
    val = get_instances("val")
    gold, mask = gold_indices(val), simulation_records(val)[2]
    other, stage = competitors("stage1_v2")
    rows = []
    for split in ("val", "sim"):
        with np.load(RUNS / f"{tag}_{split}.npz") as f:
            assert np.array_equal(f["qid"], [r["query_id"] for r in val])
            assert np.array_equal(np.bincount(f["fold"]), [400] * 5)
            idx, logits = f["idx"], f["joint"]
        ids = np.vstack([idx, other])
        target = idx == gold[:, None]
        assert target.sum() == target.any(1).sum()
        for temperature in (0.5, 0.625, 0.75, 1, 1.25):
            extra = softmax_rows(stage, temperature)
            for pooled in (0, 0.5, 1):
                initial = distribution(logits, temperature, pooled)
                p, peak = project(ids, np.vstack([initial, extra]), 1, 30)
                p = p[: len(idx)]
                if not pooled and temperature == 0.75:
                    standard, _ = constrained(idx, logits, (other, stage), temperature, 1, 30)
                    np.testing.assert_array_equal(p, standard)
                ranked = rank_by(idx, p)
                hits = (ranked[:, :10] == gold[:, None]).any(1)
                rows.append(
                    dict(
                        split=split,
                        pooled=pooled,
                        T=temperature,
                        **evaluate_ranking(ranked, gold, (10, 50, 100)),
                        known=hits[mask].mean() if split == "sim" else "",
                        unknown=hits[~mask].mean() if split == "sim" else "",
                        n_target=int(target.sum()),
                        mean_top_probability=p.max(1).mean(),
                        top_hit=(ranked[:, 0] == gold).mean(),
                        nll_before=-np.log(initial[target]).mean(),
                        nll_after=-np.log(p[target]).mean(),
                        peak=peak,
                    )
                )
        print(split, "checked fixed population and both confidence scales", flush=True)
    save_grid(tag + "_calibration", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    compare(parser.parse_args().tag)
