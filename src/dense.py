"""Dense retrieval with a pretrained (not fine-tuned) BERT encoder (experiments B1-B3, E1).

Texts are encoded once and cached in artifacts/emb/<name>.npz with two poolings:
``mean`` (average of the token vectors, padding masked out) and ``cls`` (the [CLS]
vector). Scores are cosine similarities. Used by 04_dense_zero_shot.ipynb.

Model: bert-base-uncased (BookCorpus + English Wikipedia, the model used in class;
not fine-tuned on Amazon data).
"""
import numpy as np
import torch
from tqdm import tqdm

from .config import ARTIFACT_DIR, CAND_K
from .lexical import topk
from .utils import get_device

EMB_DIR = ARTIFACT_DIR / "emb"
MODEL_NAME = "bert-base-uncased"


class Encoder:
    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None):
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()   # hide the load report (unused pre-training heads)
        hf_logging.disable_progress_bar()  # no widget progress bars in executed notebooks
        self.device = device or get_device()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        if self.device != "cpu":
            self.model.half()  # inference only; ~10% faster on MPS, much faster on CUDA

    @torch.inference_mode()
    def encode(self, texts: list[str], max_length: int = 256, batch_size: int = 64,
               desc: str = "encode") -> dict[str, np.ndarray]:
        """Return {'mean': (n, 768), 'cls': (n, 768)} float16 arrays in input order.

        Texts are processed sorted by length so that each batch needs little padding.
        """
        order = np.argsort([-len(t) for t in texts])
        mean = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float16)
        cls = np.zeros_like(mean)
        for i in tqdm(range(0, len(texts), batch_size), desc=desc, mininterval=30):
            idx = order[i:i + batch_size]
            batch = self.tok([texts[j] for j in idx], truncation=True, max_length=max_length,
                             padding=True, return_tensors="pt").to(self.device)
            h = self.model(**batch).last_hidden_state.float()
            m = batch["attention_mask"].unsqueeze(-1).float()
            mean[idx] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
            cls[idx] = h[:, 0].cpu().numpy()
        return {"mean": mean, "cls": cls}


_ENCODER = None


def cached_encode(name: str, texts, **kw) -> dict[str, np.ndarray]:
    """Encode ``texts`` (list or zero-argument callable) or load artifacts/emb/<name>.npz."""
    global _ENCODER
    path = EMB_DIR / f"{name}.npz"
    if path.exists():
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    if callable(texts):
        texts = texts()
    if _ENCODER is None:
        _ENCODER = Encoder()
    out = _ENCODER.encode(texts, desc=name, **kw)
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def mean_of_groups(x: np.ndarray, group_size: int = 5) -> np.ndarray:
    """Average consecutive rows (e.g. the 5 review vectors of each query), after L2-normalising."""
    x = normalize(x)
    return x.reshape(-1, group_size, x.shape[1]).mean(axis=1)


def dense_search(Q: np.ndarray, D: np.ndarray, k: int = CAND_K, chunk: int = 1024,
                 group_size: int = 1):
    """Top-k products by cosine similarity.

    ``group_size > 1``: Q holds group_size vectors per query (one per review) and a
    product's score is the maximum over them (B3 'max').
    """
    Dn = normalize(D).T
    Qn = normalize(Q)
    out_i, out_s = [], []
    step = chunk * group_size
    for i in range(0, len(Qn), step):
        s = Qn[i:i + step] @ Dn
        if group_size > 1:
            s = s.reshape(-1, group_size, s.shape[1]).max(axis=1)
        idx, sc = topk(s, k)
        out_i.append(idx)
        out_s.append(sc)
    return np.concatenate(out_i), np.concatenate(out_s)


def dense_scores(Q: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Full cosine score matrix (n_queries, n_docs), float32."""
    return normalize(Q) @ normalize(D).T


def zscore(s: np.ndarray) -> np.ndarray:
    return (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-9)


def known_bonus_scores(Q: np.ndarray, D: np.ndarray, K: np.ndarray | None = None,
                       known_rows: np.ndarray | None = None, gamma: float = 0.0) -> np.ndarray:
    """cos(q, d) + gamma * cos(q, k_d) for the products with known training reviews.

    k_d is the embedding of product d's known training reviews (row j of K belongs to
    catalog row known_rows[j]); dense counterpart of F4 (notebook 06).
    """
    s = normalize(Q) @ normalize(D).T
    if gamma and K is not None:
        s[:, known_rows] += gamma * (normalize(Q) @ normalize(K).T)
    return s


def hybrid_search(bm25_index, query_texts: list[str], Q: np.ndarray, D: np.ndarray, w: float,
                  k: int = CAND_K, chunk: int = 256, K: np.ndarray | None = None,
                  known_rows: np.ndarray | None = None, gamma: float = 0.0):
    """E1: z(BM25) + w * z(cosine), computed in chunks of queries.

    With K / known_rows / gamma the dense score includes the known-review bonus
    (see ``known_bonus_scores``)."""
    out_i, out_s = [], []
    for i in tqdm(range(0, len(query_texts), chunk), desc="hybrid", mininterval=30):
        s = zscore(bm25_index.score(query_texts[i:i + chunk]).astype(np.float32))
        if w:
            s += w * zscore(known_bonus_scores(Q[i:i + chunk], D, K, known_rows, gamma))
        idx, sc = topk(s, k)
        out_i.append(idx)
        out_s.append(sc)
    return np.concatenate(out_i), np.concatenate(out_s)
