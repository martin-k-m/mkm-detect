"""The three learned detectors: logistic regression, boosted trees and a small 1D CNN."""

import copy

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

from .metrics import auc


class Net(nn.Module):
    """Reads each node's timeline with the same filters, then keeps the strongest
    and the average response over all nodes and ticks. So it does not matter
    which node is faulty or when."""

    def __init__(self, features: int, width: int = 32):
        super().__init__()
        # Set from the training runs. Without this a rare 0/1 flag is tiny next to busy
        # counts, and some trainings never learned it.
        self.register_buffer("mean", torch.zeros(1, 1, features, 1))
        self.register_buffer("std", torch.ones(1, 1, features, 1))
        self.body = nn.Sequential(
            nn.Conv1d(features, width, 5, padding=2), nn.ReLU(),
            nn.Conv1d(width, width, 5, padding=4, dilation=2), nn.ReLU(),
            nn.Conv1d(width, width, 5, padding=8, dilation=4), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x):  # [batch, nodes, features, time]
        b, n, f, t = x.shape
        x = (x - self.mean) / self.std
        h = self.body(x.reshape(b * n, f, t)).reshape(b, n, -1, t)
        pooled = torch.cat([h.amax(dim=(1, 3)), h.mean(dim=(1, 3))], dim=1)
        return self.head(pooled).squeeze(1)


def scores(net, x, batch=128) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        return torch.cat([net(x[i : i + batch]) for i in range(0, len(x), batch)]).numpy()


def train_cnn(x, y, xv, yv, seed=0, epochs=30, log=print, standardise=True):
    """Keep the epoch with the best validation AUC. Test data is never passed in."""
    torch.manual_seed(seed)
    net = Net(x.shape[2])
    if standardise:  # mean and spread of each input, from the training runs only
        net.mean.copy_(x.mean(dim=(0, 1, 3), keepdim=True))
        net.std.copy_(x.std(dim=(0, 1, 3), keepdim=True) + 1e-3)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    target = torch.from_numpy(y).float()
    best, best_state = -1.0, None
    for epoch in range(epochs):
        net.train()
        total = 0.0
        for idx in torch.randperm(len(x)).split(64):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx]), target[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        val = auc(yv, scores(net, xv))
        log(f"  cnn seed {seed} epoch {epoch + 1:2d}: loss {total / len(x):.3f}  val AUC {val:.3f}")
        if val > best:
            best, best_state = val, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    return net


def train_logreg(x, y, xv, yv):
    """L2-regularised logistic regression; strength picked on validation."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    norm = lambda a: torch.from_numpy((a - mean) / std).float()
    xt, target = norm(x), torch.from_numpy(y).float()
    best = None
    for l2 in (1e-4, 1e-3, 1e-2, 1e-1):
        torch.manual_seed(0)
        lin = nn.Linear(x.shape[1], 1)
        nn.init.zeros_(lin.weight)
        nn.init.zeros_(lin.bias)
        opt = torch.optim.LBFGS(lin.parameters(), max_iter=500, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(lin(xt).squeeze(1), target)
            loss = loss + l2 * (lin.weight**2).sum()
            loss.backward()
            return loss

        opt.step(closure)

        def predict(a, lin=lin):
            with torch.no_grad():
                return lin(norm(a)).squeeze(1).numpy()

        val = auc(yv, predict(xv))
        if best is None or val > best[0]:
            best = (val, predict)
    return best[1]


def train_gbt(x, y, seed, learning_rate=0.1, max_leaf_nodes=15, max_iter=100):
    """Gradient boosted trees on the same per-run summaries as logistic regression.
    Each split sees a random 70% of the inputs, which is what the seed changes."""
    model = HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, max_iter=max_iter,
        max_features=0.7, early_stopping=False, random_state=seed,
    ).fit(x, y)
    return model.decision_function  # the log odds, like the other two
