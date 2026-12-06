"""Seeding, device selection and experiment logging."""
import csv
import datetime as dt
import random
import time
from contextlib import contextmanager

import numpy as np

from .config import EXPERIMENT_LOG, SEED


def set_seed(seed: int = SEED) -> None:
    """Fix all seeds exactly as required by the project guidelines."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@contextmanager
def timer(name: str):
    t0 = time.time()
    yield
    print(f"[time] {name}: {time.time() - t0:.1f}s")


LOG_FIELDS = ["timestamp", "exp_id", "description", "val_R@10", "val_MRR@10",
              "val_R@100", "val_R@200", "val_R@10_excl", "val_R@200_excl",
              "kaggle_public", "kaggle_public_excl", "notes"]


def log_experiment(exp_id: str, description: str, metrics: dict, notes: str = "") -> None:
    """Upsert one row (keyed by exp_id) in results/experiments.csv.

    Re-running a notebook overwrites its rows but keeps the Kaggle scores and
    notes that were already filled in by hand.
    """
    rows = []
    if EXPERIMENT_LOG.exists():
        with EXPERIMENT_LOG.open(newline="") as f:
            rows = list(csv.DictReader(f))
    old = next((r for r in rows if r["exp_id"] == exp_id), {})
    row = {f: "" for f in LOG_FIELDS}
    row.update(timestamp=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), exp_id=exp_id,
               description=description, notes=notes or old.get("notes", ""),
               kaggle_public=old.get("kaggle_public", ""),
               kaggle_public_excl=old.get("kaggle_public_excl", ""))
    for k, v in metrics.items():
        if f"val_{k}" in row:
            row[f"val_{k}"] = f"{v:.4f}"
    rows = [r for r in rows if r["exp_id"] != exp_id] + [row]
    with EXPERIMENT_LOG.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        w.writeheader()
        w.writerows(rows)
