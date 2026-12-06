"""Cross-encoder reranker (experiment E3).

A bi-encoder compares two independently computed vectors. A cross-encoder reads the
reviews and one candidate product *together* ([CLS] reviews [SEP] product [SEP]), so
every review token can attend to every product token. That is far more accurate but
needs one BERT pass per (query, product) pair, so it only rescores the top-K
candidates of the first stage (BM25 + bi-encoder hybrid).

Training is list-wise, as the best bi-encoder loss (C3): per training query, a group
of the gold product and ``group_size - 1`` hard negatives sampled from the
first-stage top-50, softmax cross-entropy over the group's scores.
Used by 07_cross_encoder_rerank.ipynb (run on a GPU).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .config import SEED
from .finetune import amp_dtype


class CrossEncoder(nn.Module):
    def __init__(self, model_name: str = "bert-base-uncased"):
        super().__init__()
        from transformers import AutoModelForSequenceClassification
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        # pretrained BERT + a new linear layer on [CLS] that outputs one relevance score
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).logits.squeeze(-1).float()


def negative_pools(cand_idx: np.ndarray, gold: np.ndarray, titles: list[str], top: int = 50) -> list[np.ndarray]:
    """First-stage top-``top`` without the gold product and without products whose
    title equals the gold title (likely duplicates, i.e. false negatives)."""
    pools = []
    for row, g in zip(cand_idx[:, :top], gold):
        pools.append(np.array([int(c) for c in row if c != g and titles[c] != titles[g]], dtype=np.int64))
    return pools


class GroupDataset(Dataset):
    """(query text, [gold row, negative rows...]); negatives re-sampled at every access."""

    def __init__(self, query_texts, gold, pools, group_size=8, seed=SEED):
        self.q, self.gold, self.pools, self.n_neg = query_texts, np.asarray(gold), pools, group_size - 1
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.q)

    def __getitem__(self, i):
        pool = self.pools[i]
        negs = self.rng.choice(pool, self.n_neg, replace=len(pool) < self.n_neg)
        return self.q[i], [int(self.gold[i])] + [int(n) for n in negs]


class GroupCollator:
    """Tokenises (reviews, product) pairs; when the pair is longer than ``max_length``,
    tokens are cut from the longer of the two texts first ("longest_first")."""

    def __init__(self, tok, doc_texts, max_length=512):
        self.tok, self.docs, self.max_length = tok, doc_texts, max_length

    def __call__(self, batch):
        qs = [q for q, rows in batch for _ in rows]
        ds = [self.docs[r] for _, rows in batch for r in rows]
        return self.tok(qs, ds, truncation="longest_first", max_length=self.max_length,
                        padding=True, return_tensors="pt")


def train_cross_encoder(model, dataset, collator, device, epochs=1, batch_size=8, lr=2e-5,
                        warmup=0.1, seed=SEED) -> list[float]:
    """List-wise training: softmax cross-entropy over each query's group (gold = index 0)."""
    from transformers import get_linear_schedule_with_warmup

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collator,
                        generator=torch.Generator().manual_seed(seed), drop_last=True)
    group = dataset.n_neg + 1
    total = epochs * len(loader)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
    dtype = amp_dtype(device)
    scaler = None
    if dtype == torch.float16:
        scaler = torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()
    labels = torch.zeros(batch_size, dtype=torch.long, device=device)
    model.train()
    losses = []
    for epoch in range(epochs):
        for b in tqdm(loader, desc=f"cross-encoder epoch {epoch + 1}/{epochs}", mininterval=60):
            b = b.to(device)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=dtype is not None):
                loss = F.cross_entropy(model(**b).view(-1, group), labels)
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            losses.append(loss.item())
    model.eval()
    return losses


@torch.inference_mode()
def score_candidates(model, tok, query_texts, doc_texts, cand: np.ndarray, device,
                     max_length=512, batch_size=256, desc="rerank") -> np.ndarray:
    """Cross-encoder score for every (query i, product cand[i, j]); shape of ``cand``.
    Pairs are processed sorted by length (less padding)."""
    n, k = cand.shape
    qi = np.repeat(np.arange(n), k)
    di = cand.reshape(-1)
    order = np.argsort([-(len(query_texts[a]) + len(doc_texts[b])) for a, b in zip(qi, di)], kind="stable")
    out = np.zeros(n * k, dtype=np.float32)
    dtype = amp_dtype(device)
    for s in tqdm(range(0, len(order), batch_size), desc=desc, mininterval=60):
        idx = order[s:s + batch_size]
        b = tok([query_texts[qi[j]] for j in idx], [doc_texts[di[j]] for j in idx],
                truncation="longest_first", max_length=max_length, padding=True,
                return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=dtype is not None):
            out[idx] = model(**b).cpu().numpy()
    return out.reshape(n, k)


def _z_rows(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def fuse(cand: np.ndarray, stage1: np.ndarray, ce: np.ndarray, alpha: float | None, k: int):
    """Rerank the top-``k`` candidates: z(first-stage score) + alpha * z(cross-encoder),
    both standardised within each query's k candidates; alpha=None: cross-encoder only.
    Candidates below rank k keep their first-stage order."""
    s1, c = stage1[:, :k], ce[:, :k]
    s = _z_rows(c) if alpha is None else _z_rows(s1) + alpha * _z_rows(c)
    order = np.argsort(-s, axis=1, kind="stable")
    head = np.take_along_axis(cand[:, :k], order, axis=1)
    return np.concatenate([head, cand[:, k:]], axis=1)

