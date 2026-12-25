"""Full-batch neural baselines. Each forward pass takes features and raw adjacency."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import TEST, TRAIN, VALID, Nodes


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def support(a, self_loops=True, symmetric=True):
    """Normalize an adjacency matrix or a batch of them. Isolates get zero rows without loops."""
    b = a + torch.eye(a.shape[-1], device=a.device, dtype=a.dtype) if self_loops else a
    degree = b.sum(-1).clamp_min(1)
    if symmetric:
        inv = degree.rsqrt()
        return inv.unsqueeze(-1) * b * inv.unsqueeze(-2)
    return b / degree.unsqueeze(-1)


class MLP(nn.Module):
    """Feature-only control with the same hidden width as the GCN."""

    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        self.first = nn.Linear(inputs, hidden)
        self.last = nn.Linear(hidden, outputs)

    def forward(self, x, a):
        return self.last(F.relu(self.first(x)))


class GCN(MLP):
    """Two graph convolutions with symmetric self-loop normalization."""

    def forward(self, x, a):
        s = support(a)
        h = F.relu(self.first(s @ x))
        return self.last(s @ h)


class SAGE(nn.Module):
    """Mean GraphSAGE with separate self and neighbor weights, using all neighbors."""

    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        self.first = nn.Linear(2 * inputs, hidden)
        self.last = nn.Linear(2 * hidden, outputs)

    def forward(self, x, a):
        p = support(a, self_loops=False, symmetric=False)
        h = F.relu(self.first(torch.cat([x, p @ x], dim=-1)))
        return self.last(torch.cat([h, p @ h], dim=-1))


class Attention(nn.Module):
    """Dense additive attention. Keep heads separate for inspection."""

    def __init__(self, inputs, width, heads):
        super().__init__()
        self.projection = nn.Linear(inputs, heads * width, bias=False)
        self.left = nn.Parameter(torch.empty(heads, width))
        self.right = nn.Parameter(torch.empty(heads, width))
        nn.init.xavier_uniform_(self.left)
        nn.init.xavier_uniform_(self.right)

    def forward(self, x, a):
        heads, width = self.left.shape
        z = self.projection(x).view(len(x), heads, width).transpose(0, 1)
        src = (z * self.right[:, None, :]).sum(-1)
        dst = (z * self.left[:, None, :]).sum(-1)
        logits = F.leaky_relu(dst[:, :, None] + src[:, None, :], negative_slope=0.2)
        mask = a.bool() | torch.eye(len(a), dtype=torch.bool, device=a.device)
        weights = logits.masked_fill(~mask, -torch.inf).softmax(-1)
        return weights @ z, weights


class GAT(nn.Module):
    """Concatenate four attention heads, then classify with one output head."""

    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        if hidden % 4:
            raise ValueError("GAT hidden width must be divisible by 4")
        self.first = Attention(inputs, hidden // 4, 4)
        self.last = Attention(hidden, outputs, 1)

    def forward(self, x, a):
        h, _ = self.first(x, a)
        h = F.elu(h.transpose(0, 1).flatten(1))
        z, _ = self.last(h, a)
        return z[0]


ARCHITECTURES = {"mlp": MLP, "gcn": GCN, "sage": SAGE, "gat": GAT}


@dataclass
class Fit:
    model: nn.Module
    history: np.ndarray
    epoch: int

    @torch.no_grad()
    def predict(self, g: Nodes):
        self.model.eval()
        return self.model(tensor(g.x), tensor(g.a)).softmax(-1).numpy()


def accuracy(probabilities, g, part=TEST):
    idx = g.split == part
    return float((probabilities[idx].argmax(1) == g.y[idx]).mean())


def fit_node(g: Nodes, architecture="gcn", *, seed=7, epochs=140, hidden=16, lr=0.025):
    """Train with train labels only. Select the epoch by lowest validation cross entropy."""
    if architecture not in ARCHITECTURES or epochs < 1 or hidden < 1:
        raise ValueError("Check architecture, epochs and hidden size")
    x, a = tensor(g.x), tensor(g.a)
    train, valid = g.split == TRAIN, g.split == VALID
    y = torch.as_tensor(g.y, dtype=torch.long)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ARCHITECTURES[architecture](x.shape[1], hidden, int(g.y[train].max() + 1))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    best = float("inf")
    history = []
    for step in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(x, a)
        loss = F.cross_entropy(logits[train], y[train])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            z = model(x, a)
            val = F.cross_entropy(z[valid], y[valid]).item()
            history.append([F.cross_entropy(z[train], y[train]).item(), val])
            if val < best:
                best, epoch, state = val, step, deepcopy(model.state_dict())
    if not np.isfinite(best):
        raise FloatingPointError("Validation loss was never finite")
    model.load_state_dict(state)
    return Fit(model, np.array(history), epoch)


def save_gcn(path, model):
    """Save just the affine maps for portable NumPy or browser inference."""
    if not isinstance(model, GCN):
        raise TypeError("Expected a GCN")
    np.savez_compressed(
        path, **{name: v.detach().numpy() for name, v in model.state_dict().items()}
    )


def load_gcn(path):
    with np.load(path, allow_pickle=False) as weights:
        hidden, inputs = weights["first.weight"].shape
        outputs = weights["last.weight"].shape[0]
        with torch.random.fork_rng(devices=[]):
            model = GCN(inputs, hidden, outputs)
        model.load_state_dict({key: tensor(weights[key]) for key in weights.files})
    return model.eval()
