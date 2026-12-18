"""Direct lexical features, five-fold scores and full-fit test scores."""

import argparse
import random
import time

import numpy as np
import torch

from src.v2_meta import auxiliary, fit_oof, predict

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["extra", "oof", "predict"])
    parser.add_argument("splits", nargs="*")
    parser.add_argument("--encoders", nargs="+", choices=["BERT", "E4", "E5-warm"])
    parser.add_argument("--tag", default="e6_v2")
    parser.add_argument("--adapter", choices=["control", "blind"], default="")
    a = parser.parse_args()
    start = time.monotonic()
    if a.task == "predict":
        predict(a.encoders, a.tag, a.adapter)
    elif a.task == "oof":
        assert not a.splits or a.splits == ["val", "sim"]
        fit_oof(a.encoders, a.tag, a.adapter)
    else:
        for split in a.splits:
            auxiliary(split)
    print("seconds", time.monotonic() - start, flush=True)
