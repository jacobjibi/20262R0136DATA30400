"""Save held-out rankings for the report and produce a checked test CSV."""

import argparse
import random

import numpy as np
import torch

from src.final_pipeline import development, submit, test_ranking
from src.large_inputs import RUNS

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("experiment")
    parser.add_argument("temperature", type=float)
    parser.add_argument(
        "--arrays-only", action="store_true", help="Export ranks for a separate local writer"
    )
    args = parser.parse_args()
    print(development(args.tag, args.temperature, save=True), flush=True)
    if args.arrays_only:
        idx, qid, stats = test_ranking(args.tag, args.temperature)
        path = RUNS / f"{args.tag}_final_test.npz"
        if path.exists():
            with np.load(path) as old:
                np.testing.assert_array_equal(old["idx"], idx)
                np.testing.assert_array_equal(old["qid"], qid)
        else:
            np.savez(
                path, idx=idx, qid=qid, experiment=args.experiment, temperature=args.temperature
            )
        print(path, stats, flush=True)
    else:
        path, digest, stats = submit(args.tag, args.experiment, args.temperature)
        print(path, digest, stats, flush=True)
