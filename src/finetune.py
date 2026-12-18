"""Fine-tuning a BERT bi-encoder with learning-to-rank losses (experiments C1-C5).

One shared BERT encoder (mean pooling, L2-normalised) maps the joined reviews and
the product text into the same space; relevance = cosine similarity. The three
loss families of the Search-2 lecture are compared on the *same* candidates
(the positives of the other queries in the batch, plus optional BM25 hard negatives):

* point-wise (C1): binary cross-entropy, "is this product the answer?" per pair
* pair-wise  (C2): BPR, -log sigmoid(s(q, d+) - s(q, d-)) for every negative
* list-wise  (C3): softmax cross-entropy over all candidates (InfoNCE)

C4 adds one BM25 hard negative per query, C5 adds review-subset augmentation.
Used by 05_finetune_biencoder.ipynb (run on a GPU).

Notebook 06 (C6, C7) adds a symmetric list-wise loss (products also have to find
their query among the batch queries) and a second, review-to-review task: the five
reviews of a training query are split into two disjoint parts that have to find each
other. This trains the encoder for the dense version of F4 (test reviews compared
with the known training reviews of a product).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .config import ARTIFACT_DIR, SEED
from .data import load_catalog, review_texts

MODEL_DIR = ARTIFACT_DIR / "models"
SCALE = 20.0  # cosine similarities are multiplied by 1/temperature (temperature 0.05)


def load_backbone(cls, model_name, **kwargs):
    from transformers import AutoConfig
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    config = AutoConfig.from_pretrained(model_name, **kwargs)
    if config.model_type == "modernbert":
        config.reference_compile = False
    # DeBERTa-v3 is distributed in fp16. Autocast alone does not give AdamW fp32 weights.
    return cls.from_pretrained(model_name, config=config, torch_dtype=torch.float32)


def encoder_output(model, input_ids, attention_mask, token_type_ids):
    # RoBERTa has only one segment and ModernBERT has no segment embeddings.
    inputs = dict(input_ids=input_ids, attention_mask=attention_mask)
    if token_type_ids is not None and getattr(model.config, "type_vocab_size", 0) > 1:
        inputs["token_type_ids"] = token_type_ids
    return model(**inputs)


class BiEncoder(nn.Module):
    def __init__(self, model_name: str = "bert-base-uncased"):
        super().__init__()
        from transformers import AutoModel

        self.bert = load_backbone(AutoModel, model_name)
        self.bias = nn.Parameter(torch.tensor(-10.0))  # offset for the point-wise loss only

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        h = encoder_output(self.bert, input_ids, attention_mask, token_type_ids).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        e = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
        return F.normalize(e.float(), dim=-1)


# ------------------------------------------------------------------ losses
def ltr_loss(kind: str, q: torch.Tensor, docs: torch.Tensor, bias: torch.Tensor | None = None,
             symmetric: bool = False) -> torch.Tensor:
    """q: (B, H) queries; docs: (M, H) candidates, docs[i] is the positive of q[i].

    All other candidates (other queries' positives, hard negatives) are negatives.
    ``symmetric`` (list-wise only): average with the reverse direction, where each
    positive product has to rank its own query first among the B queries.
    """
    s = SCALE * q @ docs.T                                   # (B, M)
    B, M = s.shape
    pos_mask = torch.zeros_like(s, dtype=torch.bool)
    pos_mask[torch.arange(B), torch.arange(B)] = True
    if kind == "listwise":
        labels = torch.arange(B, device=s.device)
        loss = F.cross_entropy(s, labels)
        if symmetric:
            loss = (loss + F.cross_entropy(s[:, :B].T, labels)) / 2
        return loss
    if kind == "pointwise":
        logits = s + bias
        loss = F.binary_cross_entropy_with_logits(logits, pos_mask.float(), reduction="none")
        # positives and negatives weighted equally (1 positive vs. M-1 negatives per query)
        return loss[pos_mask].mean() + loss[~pos_mask].mean()
    if kind == "pairwise":
        s_pos = s.diagonal().unsqueeze(1)                    # (B, 1)
        return -F.logsigmoid(s_pos - s)[~pos_mask].mean()
    raise ValueError(kind)


# ------------------------------------------------------------------ data
def norm_title(t) -> str:
    return " ".join(str(t or "").lower().split())


def hard_negative_pool(cand_idx: np.ndarray, gold: np.ndarray, top: int = 50) -> list[np.ndarray]:
    """Per query: BM25 top-``top`` candidates without the gold product and without
    products whose title is identical to the gold title (likely duplicates/variants,
    which would be false negatives)."""
    titles = [norm_title(c.get("title")) for c in load_catalog()]
    pools = []
    for row, g in zip(cand_idx[:, :top], gold):
        keep = [int(c) for c in row if c != g and titles[c] != titles[g]]
        pools.append(np.array(keep, dtype=np.int64))
    return pools


class PairDataset(Dataset):
    """(query text, positive product row, hard negative row or -1)."""

    def __init__(self, instances, gold, hard_pools=None, augment=False, seed=SEED):
        self.reviews = [review_texts(t) for t in instances]
        self.gold = np.asarray(gold)
        self.hard = hard_pools
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.reviews)

    def __getitem__(self, i):
        revs = self.reviews[i]
        if self.augment:  # C5: random subset of 2-5 reviews in random order
            k = int(self.rng.integers(2, len(revs) + 1))
            revs = [revs[j] for j in self.rng.permutation(len(revs))[:k]]
        neg = -1
        if self.hard is not None and len(self.hard[i]):
            neg = int(self.rng.choice(self.hard[i]))
        return " ".join(revs), int(self.gold[i]), neg


class ReviewSplitDataset(PairDataset):
    """PairDataset plus a review-to-review pair per query (C7): the five reviews are
    split at random into two disjoint parts (2 + 3 reviews), as in the validation
    simulation of the test situation (notebook 03)."""

    def __getitem__(self, i):
        q, pos, neg = super().__getitem__(i)
        revs = self.reviews[i]
        perm = self.rng.permutation(len(revs))
        a = " ".join(revs[j] for j in sorted(perm[:2]))
        b = " ".join(revs[j] for j in sorted(perm[2:]))
        return q, pos, neg, a, b


class Collator:
    def __init__(self, tok, doc_texts, max_q=384, max_d=256, max_r=None):
        self.tok, self.docs, self.max_q, self.max_d = tok, doc_texts, max_q, max_d
        self.max_r = max_r or max_q  # review-to-review texts (2 or 3 reviews)

    def _tok(self, texts, max_length):
        return self.tok(list(texts), truncation=True, max_length=max_length, padding=True, return_tensors="pt")

    def __call__(self, batch):
        queries, pos, neg = list(zip(*batch))[:3]
        # A sampled negative is shared by the batch. Drop collisions before encoding.
        positives = set(pos)
        doc_rows = list(pos) + [n for n in neg if n >= 0 and n not in positives]
        out = (self._tok(queries, self.max_q), self._tok([self.docs[r] for r in doc_rows], self.max_d))
        if len(batch[0]) == 5:  # review-to-review pairs (ReviewSplitDataset)
            out += (self._tok([b[3] for b in batch], self.max_r), self._tok([b[4] for b in batch], self.max_r))
        return out


# ------------------------------------------------------------------ training
def amp_dtype(device: str, model_type: str = ""):
    if device == "mps":
        return torch.bfloat16 if torch.backends.mps.is_macos_or_newer(14, 0) else None
    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return None if model_type.startswith("deberta") else torch.float16
    return None


def train(model, dataset, collator, kind, device, epochs=2, batch_size=64, lr=2e-5,
          warmup=0.1, seed=SEED, symmetric=False, rr_weight=1.0, epoch_done=None) -> list[float]:
    """Train in place; returns the loss of every step.

    With a ReviewSplitDataset, ``rr_weight`` x the (symmetric list-wise) review-to-review
    loss is added to the query-product loss."""
    from transformers import get_linear_schedule_with_warmup

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collator,
                        generator=torch.Generator().manual_seed(seed), drop_last=True)
    total = epochs * len(loader)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
    dtype = amp_dtype(device, model.bert.config.model_type)
    scaler = None
    if dtype == torch.float16:  # fp16 needs loss scaling (bf16 does not)
        scaler = torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()
    model.train()
    losses = []
    for epoch in range(epochs):
        for batch in tqdm(loader, desc=f"{kind} epoch {epoch + 1}/{epochs}", mininterval=60):
            batch = [x.to(device) for x in batch]
            with torch.autocast(device_type=device, dtype=dtype, enabled=dtype is not None):
                loss = ltr_loss(kind, model(**batch[0]), model(**batch[1]), model.bias, symmetric)
                if len(batch) == 4:
                    loss = loss + rr_weight * ltr_loss("listwise", model(**batch[2]), model(**batch[3]),
                                                       symmetric=True)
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
        if epoch_done:
            epoch_done(epoch + 1, losses)
    model.eval()
    return losses


@torch.inference_mode()
def encode(model, tok, texts, device, max_length=256, batch_size=256, desc="encode") -> np.ndarray:
    """L2-normalised embeddings (float16), in input order; batches sorted by length."""
    order = np.argsort([-len(t) for t in texts])
    out = np.zeros((len(texts), model.bert.config.hidden_size), dtype=np.float16)
    dtype = amp_dtype(device, model.bert.config.model_type)
    for i in tqdm(range(0, len(texts), batch_size), desc=desc, mininterval=60):
        idx = order[i:i + batch_size]
        b = tok([texts[j] for j in idx], truncation=True, max_length=max_length,
                padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type=device, dtype=dtype, enabled=dtype is not None):
            out[idx] = model(**b).cpu().numpy()
    return out
