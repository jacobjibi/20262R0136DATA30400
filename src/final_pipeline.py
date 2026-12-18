"""Reproduce the capped E6 ranking from saved query-level model scores."""

import csv
import hashlib

import numpy as np

from .config import STUDENT_ID, SUBMISSION_DIR
from .data import get_instances, gold_indices, item_index
from .evaluate import evaluate_ranking
from .fusion import rank_by
from .large_inputs import RUNS
from .large_score import candidates
from .packed import refine, unseen_mass
from .submit import write_submission
from .train_reviews import evidence, simulation_records
from .v2_matching import constrained
from .v2_meta import rival_bank


def population(tag, split, temperature):
    """Keep all rival rows until the final assignment constraint has been checked."""
    idx, qid = candidates(split)
    with np.load(RUNS / f"{tag}_{split}.npz") as f:
        assert np.array_equal(idx, f["idx"]) and np.array_equal(qid, f["qid"])
        if split != "test":
            np.testing.assert_array_equal(np.bincount(f["fold"]), [400] * 5)
        joint = f["joint"]
        packed = None
        if "packed" in f:
            assert f["temperature"] == temperature
            packed = f["packed_idx"], f["packed"]
            weight, pass2 = float(f["weight"]), float(f.get("pass2", 1.0))
            adaptive = bool(f.get("adaptive", False))
    assert joint.shape == idx.shape and np.isfinite(joint).all()
    if split != "test":
        bank = rival_bank(False)
        idx = np.vstack([idx, bank["idx"]])
        joint = np.vstack([joint, bank["scores"]])
    p, peak = constrained(idx, joint, temperature=temperature, cap=1.0, iterations=30)
    if packed is not None:
        assert len(packed[0]) == len(qid)
        if adaptive:
            n = len(qid)
            weight = weight * unseen_mass(idx[:n], p[:n], evidence(split)[1])
        p, peak = refine(idx, p, *packed, weight, pass2)
    return idx, qid, p, peak


def capped(tag, split, temperature):
    idx, qid, p, peak = population(tag, split, temperature)
    return idx[: len(qid)], qid, p[: len(qid)], peak


def development(tag, temperature, save=False):
    val = get_instances("val")
    gold = gold_indices(val)
    known = simulation_records(val)[2]
    metrics = {}
    for split in ("val", "sim"):
        idx, qid, p, peak = capped(tag, split, temperature)
        ranked = rank_by(idx, p)
        result = evaluate_ranking(ranked, gold, (10, 50, 100))
        if split == "sim":
            hit = (ranked[:, :10] == gold[:, None]).any(1)
            result.update(known=float(hit[known].mean()), unknown=float(hit[~known].mean()))
        metrics[split] = dict(result, max_mass=peak)
        if save:
            path = RUNS / f"{tag}_final_{split}.npz"
            if path.exists():
                with np.load(path) as old:
                    np.testing.assert_array_equal(old["qid"], qid)
                    np.testing.assert_array_equal(old["idx"], idx)
                    saved = old["scores"]
                    previous = rank_by(idx, saved)
                    changed = np.nonzero(previous != ranked)[1] + 1
                    print(
                        split,
                        "max probability delta",
                        abs(saved - p).max(),
                        "different ranks",
                        len(changed),
                        "first changed",
                        changed.min(initial=101),
                        flush=True,
                    )
                    np.testing.assert_allclose(saved, p, atol=1e-14, rtol=0)
                    np.testing.assert_array_equal(previous[:, :10], ranked[:, :10])
            else:
                np.savez(path, idx=idx, qid=qid, scores=p)
    return metrics


def test_ranking(tag, temperature):
    idx, qid, p, peak = capped(tag, "test", temperature)
    ranked_idx = rank_by(idx, p)
    top = ranked_idx[:, :10]
    assert top.shape == (19858, 10)
    known = gold_indices(get_instances("train_full"))
    audit = dict(
        peak=peak,
        max_row_error=float(abs(p.sum(1) - 1).max()),
        distinct_first=len(np.unique(top[:, 0])),
        known_first=float(np.isin(top[:, 0], known).mean()),
        known_ten=float(np.isin(top, known).mean()),
        known_mass=float((p * np.isin(idx, known)).sum() / len(p)),
    )
    return ranked_idx, qid, audit


def submit(tag, experiment, temperature):
    ranked_idx, qid, audit = test_ranking(tag, temperature)
    top = ranked_idx[:, :10]
    path = SUBMISSION_DIR / experiment / f"{STUDENT_ID}_final.csv"
    if path.exists():
        # Never overwrite a previous experiment with different predictions.
        ids = item_index()[0]
        with path.open(newline="", encoding="utf-8") as file:
            rows = csv.reader(file)
            assert next(rows) == ["query_id"] + [f"item_id_{k}" for k in range(1, 11)]
            for query, picks, row in zip(qid, top, rows, strict=True):
                if row != [str(query)] + [str(ids[i]) for i in picks]:
                    raise FileExistsError(path)
    path = write_submission(ranked_idx, experiment)
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), audit
