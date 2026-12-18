"""Train a single large model. Smoke uses repeated draws of one batch and writes no weights."""

import argparse
import random

import numpy as np
import torch

from src.large_fit import CONFIG, train

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=CONFIG)
    parser.add_argument("micro", type=int)
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--pilot", action="store_true", help="time a smoke on the old top 50")
    parser.add_argument(
        "--tail", type=int, default=0, help="update only the last N E4 blocks and head"
    )
    parser.add_argument("--sample", type=int, help="E4 training query count, drawn at seed 42")
    args = parser.parse_args()
    train(args.model, args.micro, args.smoke, args.pilot, args.tail, args.sample)
