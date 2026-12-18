"""Cache only the original pretrained encoders and their tokenizers. No training data downloads."""

import argparse
import hashlib
import random

import numpy as np
import torch

from src.config import ARTIFACT_DIR

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

RELEASES = {
    "google-bert/bert-base-uncased": (
        "86b5e0934494bd15c9632b12f734a8a67f723594",
        ["model.safetensors", "tokenizer.json", "vocab.txt"],
        "68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3",
    ),
    "answerdotai/ModernBERT-large": (
        "45bb4654a4d5aaff24dd11d4781fa46d39bf8c13",
        ["model.safetensors", "tokenizer.json", "special_tokens_map.json"],
        "44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f",
    ),
    "microsoft/deberta-v3-large": (
        "64a8c8eab3e352a784c658aef62be1662607476f",
        ["pytorch_model.bin", "spm.model"],
        "dd5b5d93e2db101aaf281df0ea1216c07ad73620ff59c5b42dccac4bf2eef5b5",
    ),
}
BACKBONES = ARTIFACT_DIR / "pretrained"


def cache(include_deberta=False):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    for repo, (revision, files, digest) in RELEASES.items():
        if repo == "microsoft/deberta-v3-large" and not include_deberta:
            continue
        dest = BACKBONES / repo.split("/")[-1]
        required = ["config.json", "tokenizer_config.json", *files]
        if not all((dest / name).is_file() for name in required):
            snapshot_download(
                repo, revision=revision, local_dir=dest, allow_patterns=required, token=False
            )
        with (dest / files[0]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected pretrained weights in {dest}")
        config = AutoConfig.from_pretrained(dest, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(dest, local_files_only=True)
        print(
            repo,
            revision,
            config.model_type,
            config.hidden_size,
            tok.__class__.__name__,
            sum((dest / name).stat().st_size for name in required),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["cache"])
    parser.add_argument("--include-deberta", action="store_true", help="archived E4 ablation")
    cache(parser.parse_args().include_deberta)
