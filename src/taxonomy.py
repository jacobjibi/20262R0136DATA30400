"""D1. A projected instance and graph-propagated leaf prototypes, following P5b."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import get_instances, gold_indices, load_taxonomy
from .retrieval import embedding


def adjacency(paths):
    """Row-normalised mean over the leaf itself, siblings and broader branches."""
    graph = np.eye(len(paths), dtype=np.float32)
    for level, weight in [(3, 0.5), (2, 0.25), (1, 0.125)]:
        keys = np.array([" > ".join(path.split(" > ")[:level]) for path in paths])
        shared = keys[:, None] == keys
        graph += weight * shared / shared.sum(1, keepdims=True)
    return torch.from_numpy(graph / graph.sum(1, keepdims=True))


class LabelGCN(nn.Module):
    def __init__(self, x, y, graph):
        super().__init__()
        self.register_buffer("center", x.mean(0))
        means = torch.zeros(len(graph), x.shape[1]).index_add_(0, y, x - self.center)
        self.register_buffer("leaves", graph @ F.normalize(means))
        self.instance = nn.Linear(x.shape[1], 256, bias=False)
        self.label = nn.Linear(x.shape[1], 256, bias=False)
        self.dropout = nn.Dropout(0.15)

    def forward(self, x):
        q = F.normalize(self.instance(self.dropout(x - self.center)))
        h = F.normalize(self.label(self.leaves))
        return 20 * q @ h.T


def fit_category(use_graph):
    paths = load_taxonomy()
    ids = {path: i for i, path in enumerate(paths)}
    train = get_instances("train")
    y = torch.tensor([ids[t["category_path"]] for t in train]).repeat(2)
    x = torch.from_numpy(np.vstack([embedding("C6", "train_queries"),
                                    embedding("C6", "products")[gold_indices(train)]]))
    graph = adjacency(paths) if use_graph else torch.eye(len(paths))
    model = LabelGCN(x, y, graph)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    losses = []
    for _ in range(15):
        for batch in torch.randperm(len(x)).split(512):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[batch]), y[batch])
            loss.backward()
            opt.step()
            losses.append(loss.item())
    return model.eval(), losses


@torch.inference_mode()
def probabilities(model, name):
    return torch.cat([model(x).softmax(1) for x in torch.from_numpy(embedding("C6", name)).split(2048)]).numpy()


def agreement(q, d, idx):
    """Independent leaf posteriors give P(same leaf) as their inner product."""
    return np.vstack([np.einsum("ij,ikj->ik", q[i:i+128], d[idx[i:i+128]])
                      for i in range(0, len(q), 128)])
