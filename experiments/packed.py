"""Test one to three product orders on the E6 top sixteen."""

import argparse
from itertools import product
import random
import time

import numpy as np
import torch

from experiments.competition import save_grid
from src.data import get_instances, gold_indices
from src.evaluate import evaluate_ranking
from src.finetune import MODEL_DIR
from src.final_pipeline import capped, population
from src.fusion import claims, rank_by
from src.large_fit import device_check
from src.large_inputs import Corpus, RUNS, TAGS
from src.large_score import candidates
from src.packed import ListPacker, PackedRanker, WIDTH, prefix_order, refine, update_head, rematch
from src.packed import unseen_mass
from src.train_reviews import evidence, simulation_records
from src.v2_matching import bethe, project

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def inputs(tag, split, temperature):
    idx, qid = candidates(split)
    with np.load(RUNS / f"{tag}_{split}.npz") as f:
        assert np.array_equal(idx, f["idx"]) and np.array_equal(qid, f["qid"])
        if split != "test":
            assert np.array_equal(np.bincount(f["fold"]), [400] * 5)
            yield "raw", idx, qid, f["raw"]
    _, _, prob, _ = capped(tag, split, temperature)
    yield "joint", idx, qid, np.log(prob)


@torch.inference_mode()
def score(tag, batch, splits, smoke, temperature, orders, joint_only=False, test_part=None):
    assert not test_part or splits == ["test"] or smoke
    device = device_check()
    corpus = Corpus("E7")
    model = PackedRanker(corpus.backbone)
    path = MODEL_DIR / f"{TAGS['E7']}.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval().to(device)
    for split in splits:
        queries, _ = corpus.split(split)
        dest = RUNS / f"e7_packed_{tag}_{split}.npz"
        part = test_part if split == "test" else None
        first_path = dest.with_name(dest.stem + "_first.npz")
        if part == 1:
            dest = first_path
        if not smoke and dest.exists():
            raise FileExistsError(dest)
        out = dict(temperature=temperature)
        for key, idx, qid, base in inputs(tag, split, temperature):
            if joint_only and key == "raw":
                continue
            pack = ListPacker(corpus)
            ids = rank_by(idx, base)[:, :WIDTH]
            offset = 0
            if part:
                # Split only at a batch boundary. Reproduce the uninterrupted permutation stream.
                middle = len(ids) // (2 * batch) * batch
                assert 0 < middle < len(ids)
                if part == 1:
                    ids = ids[:middle]
                    out["batch"] = batch
                else:
                    offset = middle
                    with np.load(first_path) as f:
                        assert f["batch"] == batch and f["temperature"] == temperature
                        np.testing.assert_array_equal(f["qid"], qid[:offset])
                        np.testing.assert_array_equal(f["joint_idx"], ids[:offset])
                        prior = f["joint"]
                    assert prior.shape == (orders, offset, WIDTH) and np.isfinite(prior).all()
                    for _ in range(offset * orders):
                        pack.rng.permutation(WIDTH)
            if smoke:
                ids = ids[: offset + 128]
            t = time.monotonic()
            result = []
            for start in range(offset, len(ids), batch):
                docs = ids[start : start + batch]
                pairs = list(zip(queries[start : start + len(docs)], docs, strict=True))
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    logits = [model(**pack(pairs).to(device)) for _ in range(orders)]
                result.append(torch.stack(logits).cpu().numpy())
            values = np.concatenate(result, axis=1)
            elapsed = time.monotonic() - t
            n = len(ids) - offset
            if offset:
                values = np.concatenate((prior, values), axis=1)
            assert values.shape == (orders, *ids.shape) and np.isfinite(values).all()
            out[key + "_idx"] = ids
            out[key] = values
            out["qid"] = qid[: len(ids)]
            print(
                "E7",
                split,
                key,
                n,
                "rows",
                elapsed,
                "seconds",
                n / elapsed,
                "queries/s orders",
                orders,
                flush=True,
            )
        if not smoke:
            np.savez(dest, **out)


def grid(tag, task):
    recalculate = task in ("cap", "add")
    records = get_instances("val")
    gold = gold_indices(records)
    mask = simulation_records(records)[2]
    rows = []
    for split in ("val", "sim"):
        with np.load(RUNS / f"e7_packed_{tag}_{split}.npz") as f:
            temp = float(f["temperature"])
            if recalculate:
                docs, qid, prob, peak = population(tag, split, temp)
                views = [("joint", docs[: len(qid)], qid, np.log(prob[: len(qid)]))]
            else:
                views = inputs(tag, split, temp)
            for key, idx, qid, base in views:
                if key == "raw" and "raw" not in f:
                    continue
                assert np.array_equal(qid, f["qid"])
                baseline = rank_by(idx, base)
                previous = (baseline[:, :10] == gold[:, None]).any(1)
                logits = f[key]
                for n, w in product(
                    range(1, len(logits) + 1), (0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1)
                ):
                    packed = f[key + "_idx"], logits[:n].mean(0)
                    if recalculate:
                        if w:
                            full, largest = refine(docs, prob, *packed, w, additive=task == "add")
                        else:
                            full, largest = prob, peak
                        scores = full[: len(qid)]
                    else:
                        scores = prefix_order(idx, base, *packed, w)
                    ranked = rank_by(idx, scores)
                    if not recalculate:
                        assert np.array_equal(ranked[:, WIDTH:], baseline[:, WIDTH:])
                    if w == 0:
                        assert np.array_equal(ranked, baseline)
                    hit = (ranked[:, :10] == gold[:, None]).any(1)
                    rows.append(
                        dict(
                            split=split,
                            variant=key,
                            orders=n,
                            weight=w,
                            **evaluate_ranking(ranked, gold, (10, 16, 50, 100)),
                            max_mass=largest if recalculate else "",
                            gained=(hit & ~previous).sum(),
                            lost=(~hit & previous).sum(),
                            known=hit[mask].mean() if split == "sim" else "",
                            unknown=hit[~mask].mean() if split == "sim" else "",
                        )
                    )
    save_grid("e7_packed_" + tag + ("_" + task if recalculate else ""), rows)


def freeze(tag, splits, orders, weight, pass2, adaptive):
    """Keep the original E6 logits and E7 evidence so replay recomputes both caps."""
    assert weight is not None and 0 < weight <= 1
    for split in splits:
        prefix = "e7" if orders == 3 else f"e7_{orders}"
        dest = RUNS / f"{prefix}_{tag}_{split}.npz"
        if dest.exists():
            raise FileExistsError(dest)
        with (
            np.load(RUNS / f"{tag}_{split}.npz") as base,
            np.load(RUNS / f"e7_packed_{tag}_{split}.npz") as saved,
        ):
            np.testing.assert_array_equal(base["qid"], saved["qid"])
            logits = saved["joint"]
            assert len(logits) >= orders and np.isfinite(logits).all()
            scores = logits[:orders].mean(0)
            temp = float(saved["temperature"])
            idx, _, p, _ = capped(tag, split, temp)
            np.testing.assert_array_equal(idx, base["idx"])
            np.testing.assert_array_equal(rank_by(idx, np.log(p))[:, :WIDTH], saved["joint_idx"])
            np.savez(
                dest,
                **base,
                packed_idx=saved["joint_idx"],
                packed=scores,
                temperature=temp,
                pass2=pass2,
                adaptive=adaptive,
                weight=weight,
                orders=orders,
            )
        print(split, dest.name, scores.shape, orders, weight, flush=True)


def second_pass(tag, orders, weight, task, adaptive):
    """Fixed first shortlist and E7 evidence. Tune the final matching rule on both views."""
    assert task != "second" or weight is not None
    temperatures = (0.7, 0.8, 0.9, 0.95, 1, 1.05, 1.1, 1.2, 1.3)
    records = get_instances("val")
    gold, mask = gold_indices(records), simulation_records(records)[2]
    rows = []
    for split in ("val", "sim"):
        with np.load(RUNS / f"e7_packed_{tag}_{split}.npz") as f:
            ids, qid, initial, _ = population(tag, split, float(f["temperature"]))
            np.testing.assert_array_equal(qid, f["qid"])
            products, logits = f["joint_idx"], f["joint"]
            assert orders <= len(logits)
        seen = list(evidence(split)[1])
        first = rank_by(ids[: len(qid)], initial[: len(qid)])
        before = (first[:, :10] == gold[:, None]).any(1)

        def measure(key, p, t="", beta="", ratio="", n=orders, w=weight):
            rank = rank_by(ids[: len(qid)], p[: len(qid)])
            hit = (rank[:, :10] == gold[:, None]).any(1)
            assert np.isfinite(p).all() and (p > 0).all()
            rows.append(
                dict(
                    split=split,
                    variant=key,
                    orders=n,
                    weight=w,
                    T=t,
                    beta=beta,
                    gamma_ratio=ratio,
                    max_mass=claims(ids, p).max(),
                    row_error=abs(p.sum(1) - 1).max(),
                    **evaluate_ranking(rank, gold, (1, 10, 16, 50, 100)),
                    gained=(hit & ~before).sum(),
                    lost=(~hit & before).sum(),
                    known=hit[mask].mean() if split == "sim" else "",
                    unknown=hit[~mask].mean() if split == "sim" else "",
                )
            )

        m = len(qid)
        unseen = unseen_mass(ids[:m], initial[:m], seen)
        if task != "second":
            # E7 sees metadata only. Test reducing its influence when first-pass mass
            # concentrates on products with known reviews, without looking up gold labels.
            settings = (
                (1, 0.5, False),
                (2, 0.5, False),
                (3, 0.3, False),
                (3, 0.4, False),
                (3, 0.4, True),
            )
            if task == "fine":
                temperatures = (0.5, 0.55, 0.6, 0.625, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1)
                settings = [(1, w, False) for w in (0.45, 0.5, 0.55)]
                settings += [(3, w, False) for w in (0.25, 0.3, 0.35)]
            for n, w, additive in settings:
                modes = (False, True) if task == "weights" and n == 3 else (n == 3,)
                for scale in modes:
                    key = ("adaptive" if scale else "fixed") + ("-add" if additive else "")
                    scores = logits[:n].mean(0)
                    values = update_head(
                        ids,
                        initial,
                        products,
                        scores,
                        w * unseen if scale else w,
                        additive=additive,
                    )
                    for t in temperatures:
                        measure(key, rematch(ids, values, t)[0], t, n=n, w=w)
            continue
        values = update_head(
            ids, initial, products, logits[:orders].mean(0), weight * unseen if adaptive else weight
        )
        measure("pass1", initial)
        measure("before-pass2", values)
        for t in temperatures:
            measure("cap", rematch(ids, values, t)[0], t)
        logp = np.log(values)
        for beta, ratio in product(
            (0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3), (1, 1.5, 2, 2.5) if seen else (1,)
        ):
            b, _, _, _ = bethe(ids, logp, beta=beta, seen=seen, ratio=ratio)
            measure("BP", b, beta=beta, ratio=ratio)
            b /= b.sum(1, keepdims=True)
            measure("BP-cap", project(ids, b, 1, 30)[0], beta=beta, ratio=ratio)
        print(split, "second pass complete", flush=True)
    suffix = task + ("_adaptive" if adaptive else "")
    save_grid(f"e7_packed_{tag}_{suffix}", rows)


def audit(tag):
    """Keep both chosen rules fixed. Vary only the order or the second-pass rivals."""
    records = get_instances("val")
    gold, mask = gold_indices(records), simulation_records(records)[2]
    n, m = len(gold), int(mask.sum())
    assert (n, m) == (2000, 1000)
    rows = []
    for model in (f"e7_1_{tag}", f"e7_{tag}"):
        for split in ("val", "sim"):
            with (
                np.load(RUNS / f"{model}_{split}.npz") as f,
                np.load(RUNS / f"e7_packed_{tag}_{split}.npz") as packed,
                np.load(RUNS / f"{model}_final_{split}.npz") as final,
            ):
                ids, qid, initial, _ = population(tag, split, float(f["temperature"]))
                assert ids.shape == initial.shape == (20000, 100)
                for src in (packed, f, final):
                    np.testing.assert_array_equal(src["qid"], qid)
                np.testing.assert_array_equal(final["idx"], ids[:n])
                products, logits = packed["joint_idx"], packed["joint"]
                np.testing.assert_array_equal(products, f["packed_idx"])
                count, temp = int(f["orders"]), float(f["pass2"])
                np.testing.assert_array_equal(logits[:count].mean(0), f["packed"])
                w = float(f["weight"])
                weight = (
                    w * unseen_mass(ids[:n], initial[:n], evidence(split)[1])
                    if f["adaptive"]
                    else w
                )
                saved = final["scores"]
                reference = rank_by(ids[:n], saved)
            for label, scores in zip(
                ("first", "second", "third", "mean"), [*logits, logits.mean(0)], strict=True
            ):
                work = update_head(ids, initial, products, scores, weight)
                p, peak = rematch(ids, work, temp)
                ranked = rank_by(ids[:n], p[:n])
                rows.append(
                    dict(
                        split=split,
                        variant=model + "-" + label,
                        weight=w,
                        T=temp,
                        max_mass=peak,
                        **evaluate_ranking(ranked, gold, (10, 50, 100)),
                    )
                )
                if label != ("first" if count == 1 else "mean"):
                    continue
                # CPU math libraries can resolve near ties differently far below the cutoff.
                changed = np.nonzero(ranked != reference)[1] + 1
                ordered = np.take_along_axis(saved, np.argsort(-p[:n], axis=1, kind="stable"), 1)
                gap = abs(ordered - np.sort(saved, axis=1)[:, ::-1]).max()
                delta = abs(saved - p[:n]).max()
                print(
                    model,
                    split,
                    "max probability delta",
                    delta,
                    "changed",
                    len(changed),
                    "first changed",
                    changed.min(initial=101),
                    "max gap",
                    gap,
                    flush=True,
                )
                assert delta <= 1e-14 and gap <= 2e-14
                np.testing.assert_array_equal(ranked[:, :10], reference[:, :10])
                np.testing.assert_array_equal(ranked == gold[:, None], reference == gold[:, None])
                if split == "val":
                    control = ranked[mask]
                    scenario_ids, scenario = ids.copy(), work.copy()
                    control_peak = peak
                else:
                    # Hold the first cap and packed lists fixed. Only perturb the second cap.
                    scenario_ids[-m:] = ids[:n][mask]
                    scenario[-m:] = work[:n][mask]
                    repeated, peak = rematch(scenario_ids, scenario, temp)
                    stressed = rank_by(scenario_ids[:n], repeated[:n])[mask]
                    for kind, ranking, mass in (
                        ("control", control, control_peak),
                        ("repeated", stressed, peak),
                    ):
                        rows.append(
                            dict(
                                split="repeat-stress",
                                variant=model + "-" + kind,
                                weight=w,
                                T=temp,
                                max_mass=mass,
                                **evaluate_ranking(ranking, gold[mask], (10, 50, 100)),
                            )
                        )
    assert len(rows) == 20
    save_grid(f"e7_packed_{tag}_audit", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task",
        choices=["score", "grid", "cap", "add", "freeze", "second", "weights", "fine", "audit"],
    )
    parser.add_argument("batch", type=int)
    parser.add_argument("splits", nargs="*")
    parser.add_argument("--tag", default="e6_v2")
    parser.add_argument("--orders", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--weight", type=float)
    parser.add_argument("--pass2", type=float, default=1.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--joint-only", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--test-part", type=int, choices=(1, 2))
    a = parser.parse_args()
    if a.task in ("score", "freeze"):
        assert a.splits and set(a.splits) <= {"val", "sim", "test"}
    if a.task == "score":
        score(a.tag, a.batch, a.splits, a.smoke, a.temperature, a.orders, a.joint_only, a.test_part)
    elif a.task == "freeze":
        freeze(a.tag, a.splits, a.orders, a.weight, a.pass2, a.adaptive)
    elif a.task in ("second", "weights", "fine"):
        second_pass(a.tag, a.orders, a.weight, a.task, a.adaptive)
    elif a.task == "audit":
        audit(a.tag)
    else:
        grid(a.tag, a.task)
