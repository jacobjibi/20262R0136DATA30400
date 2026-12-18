"""Tokenize the four supplied files once per encoder family on CPU."""

import argparse
import random

import numpy as np
import torch

from src.large_inputs import cache_tokens

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=("C8", "E4", "BERT"))
    for name in parser.parse_args().models:
        cache_tokens(name)
