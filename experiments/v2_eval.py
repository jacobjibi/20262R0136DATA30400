"""Compare the same 2,000 development rows before and after adding 18,000 competitors."""

import argparse
from itertools import product
import random

import numpy as np
import torch

from experiments.competition import save_grid
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.fusion import rank_by, zrows
from src.large_inputs import RUNS
from src.stack import competitors
from src.train_reviews import evidence, simulation_records
from src.v2_matching import bethe, constrained, floored, mix
from src.v2_meta import base_fusion, scores

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def compare(tag, encoders, stacked, cascade=False):
    records = get_instances("val")
    gold = gold_indices(records)
    mask = simulation_records(records)[2]
    extra = competitors("stage1_v2")
    output = []
    views = {}
    for split in ("val", "sim"):
        idx, qid, x = scores(split, encoders)
        seen = list(evidence(split)[1])

        def record(
            key,
            value,
            pop=False,
            t="",
            beta="",
            floor="",
            cap="",
            steps="",
            max_mass="",
            w="",
            ratio="",
            row_error="",
            column_error="",
        ):
            ranked = rank_by(idx, value)
            hits = (ranked[:, :10] == gold[:, None]).any(1)
            output.append(
                dict(
                    split=split,
                    variant=key,
                    population=20000 if pop else 2000,
                    T=t,
                    beta=beta,
                    floor=floor,
                    cap=cap,
                    steps=steps,
                    max_mass=max_mass,
                    weight=w,
                    gamma_ratio=ratio,
                    row_error=row_error,
                    column_error=column_error,
                    **evaluate_ranking(ranked, gold, (10, 50, 100)),
                    known=hits[mask].mean() if split == "sim" else "",
                    unknown=hits[~mask].mean() if split == "sim" else "",
                )
            )

        def messages(key, values):
            for beta, ratio in product((0.5, 1, 1.5, 2, 3), (1, 2) if seen else (1,)):
                p, _, _, diag = bethe(idx, values, extra, beta, seen, ratio)
                record(key + "-BP", p, True, beta=beta, ratio=ratio, steps=35, **diag)

        def calibrate(key, values):
            if key != "mean":
                messages(key, values)
            for t, beta, floor in product((0.75, 1, 1.25), (0.25, 0.5, 0.75), (0.1, 0.25)):
                record(
                    key + "-floor",
                    floored(idx, values, extra, t, beta, floor),
                    True,
                    t,
                    beta,
                    floor,
                )
            for t, cap, steps in product((0.5, 0.75, 1, 1.25), (1.0, 1.25), (5, 30)):
                prob, largest = constrained(idx, values, extra, t, cap, steps)
                record(key + "-cap", prob, True, t, cap=cap, steps=steps, max_mass=largest)

        if cascade:
            with np.load(RUNS / f"{tag}_{split}.npz") as f:
                assert np.array_equal(f["idx"], idx) and np.array_equal(f["qid"], qid)
                assert np.array_equal(np.bincount(f["fold"]), [400] * 5)
                assert int(f["e5_depth"]) in (50, 60) and f["encoder"] == "E5-warm"
                raw, joint = f["raw"], f["joint"]
            assert raw.shape == joint.shape == idx.shape
            assert np.isfinite(raw).all() and np.isfinite(joint).all()
            record("E6-fields", raw)
            record("E6-joint", joint, True)
            calibrate("joint", joint)
            views[split] = idx, joint
            continue

        for key in ("scores", "C5", "C6", "C8", *encoders):
            values = x[key]
            record(key, values)
            record(key + "-hub", floored(idx, values, extra), True, 1, 0.75, 0.1)
        for key in encoders:
            for alpha in (0.25, 0.5, 1, 1.5, 2):
                fused = zrows(x["scores"]) + alpha * zrows(x[key])
                record(key + "-hybrid", fused, w=alpha)
                record(key + "-hybrid-hub", floored(idx, fused, extra), True, 1, 0.75, 0.1, w=alpha)
        base = base_fusion(x, encoders)
        corrected = floored(idx, base, extra)
        record("mean-hybrid", base)
        record("mean-hybrid-hub", corrected, True, 1, 0.75, 0.1)
        messages("retrieval", x["scores"])
        messages("mean", base)
        if not stacked:
            continue
        with np.load(RUNS / f"{tag}_{split}.npz") as f:
            assert np.array_equal(f["idx"], idx) and np.array_equal(f["qid"], qid)
            assert np.array_equal(np.bincount(f["fold"]), [400] * 5)
            raw, rivals, joint = f["raw"], f["rivals"], f["joint"]
            record("E6-joint-core", f["core"], True)
            record("E6-joint-reviews", f["reviews"], True)
        record("E6-fields", raw)
        record("E6-rivals", rivals, True)
        record("E6-joint", joint, True)
        for weight in (0, 0.25, 0.5, 0.75, 1):
            record("rivals-hybrid", mix(rivals, corrected, weight), True, 1, 0.75, 0.1, w=weight)
            record("joint-hybrid", mix(joint, corrected, weight), True, 1, 0.75, 0.1, w=weight)
            record("fields-hybrid", mix(raw, base, weight), w=weight)
        for key, values in (
            ("mean", base),
            ("fields", raw),
            ("rivals", rivals),
            ("joint", joint),
            ("joint-blend", mix(joint, corrected, 0.5)),
            ("blend", mix(rivals, corrected, 0.5)),
        ):
            calibrate(key, values)
        views[split] = idx, mix(rivals, corrected, 0.5)
    if stacked or cascade:
        # Keep the query population at 20k. Repeat each of 1,000 known products in a second view.
        idx, values = views["val"]
        other_idx, other_scores = views["sim"]
        population = (
            np.vstack([extra[0][:17000], other_idx[mask]]),
            np.vstack([extra[1][:17000], other_scores[mask]]),
        )
        split = "repeat-stress"
        for label, inputs in (("control", extra), ("repeated", population)):
            for t in (0.5, 0.75, 1, 1.25):
                p, largest = constrained(idx, values, inputs, t, 1.0, 30)
                results = evaluate_ranking(rank_by(idx, p)[mask], gold[mask], (10, 50, 100))
                row = {key: "" for key in output[0]}
                row.update(
                    split=split,
                    variant=label,
                    population=20000,
                    T=t,
                    cap=1.0,
                    steps=30,
                    max_mass=largest,
                    **results,
                )
                output.append(row)
    save_grid(tag, output)
    for split in ("val", "sim"):
        print(
            split,
            max((r for r in output if r["split"] == split), key=lambda r: r["R@10"]),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("encoders", nargs="+", choices=["BERT", "E4", "E5-warm"])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--stacked", action="store_true")
    group.add_argument("--cascade", action="store_true")
    args = parser.parse_args()
    compare(args.tag, args.encoders, args.stacked, args.cascade)
