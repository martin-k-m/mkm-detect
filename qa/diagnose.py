"""Why did some CNN trainings fail? How the fix (scaling the inputs) was chosen.

    python -m qa.diagnose .work/traces-6000.jsonl.gz [settings, comma separated] [trainings each]

Uses the train and validation seeds only. Test seeds are never parsed, so nothing
chosen from this output has seen them. All five settings, six trainings each, take
about 35 minutes on 6 threads.
"""

import copy
import gzip
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

from qa.data import FAULTS, FEATURES, featurize, split_of
from qa.metrics import auc, threshold_for
from qa.model import Net, scores

TOTAL = 6000  # the split the results use: train 0-2399, validation 2400-2999


def one(line):
    t = json.loads(line)
    return t["seed"], t["kind"], t["fired"], featurize(t["ticks"])


def load(path):
    with gzip.open(path, "rt") as f:
        lines = [ln for ln in f if split_of(int(ln[8 : ln.index(",")]), TOTAL) in ("train", "val")]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(one, lines, chunksize=8))
    rows = [r for r in rows if r[1] == "healthy" or r[2]]
    out = {}
    for name in ("train", "val"):
        part = [r for r in rows if split_of(r[0], TOTAL) == name]
        kinds = np.array([r[1] for r in part])
        out[name] = (torch.from_numpy(np.stack([r[3] for r in part])), (kinds != "healthy").astype(int), kinds)
    return out


class NormNet(Net):
    """Net with batch normalisation after each convolution."""

    def __init__(self, features, width=32):
        super().__init__(features, width)
        layers = []
        for layer in self.body:
            layers.append(layer)
            if isinstance(layer, nn.Conv1d):
                layers.append(nn.BatchNorm1d(width))
        self.body = nn.Sequential(*layers)


def train(x, y, xv, yv, seed, epochs=30, lr=3e-3, net_class=Net):
    """The same loop as qa.model.train_cnn, with the settings open."""
    torch.manual_seed(seed)
    net = net_class(x.shape[2])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    target = torch.from_numpy(y).float()
    best, best_state, best_epoch, curve = -1.0, None, 0, []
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
        curve.append((total / len(x), val))
        if val > best:
            best, best_state, best_epoch = val, copy.deepcopy(net.state_dict()), epoch + 1
    net.load_state_dict(best_state)
    return net, best, best_epoch, curve


def dead_channels(net, x):
    """Convolution channels that never fire on these runs, per ReLU layer."""
    net.eval()
    out = []
    with torch.no_grad():
        b, n, f, t = x.shape
        h = x.reshape(b * n, f, t)
        for layer in net.body:
            h = layer(h)
            if isinstance(layer, nn.ReLU):
                out.append(int((h.amax(dim=(0, 2)) == 0).sum()))
    return out


def signals(x, kinds):
    """Share of runs of each kind that show the plain sign of each fault."""
    col = {name: i for i, name in enumerate(FEATURES)}
    test = {
        "claim above log": x[:, :, col["claimed_gap"]].amax(dim=(1, 2)) > 0,
        "checksum differs": x[:, :, col["checksum_mismatch"]].amax(dim=(1, 2)) > 0,
        "log shorter": x[:, :, col["len_low"]].amin(dim=(1, 2)) < 0,
    }
    for kind in ("healthy", *FAULTS):
        keep = torch.from_numpy(kinds == kind)
        print(f"  {kind:14s} n={int(keep.sum()):4d} " + "  ".join(f"{k}: {v[keep].float().mean():.3f}" for k, v in test.items()))


def report(name, seed, net, best, best_epoch, curve, xv, yv, kv, secs):
    s = scores(net, xv)
    flagged = s >= threshold_for(yv, s, 0.05)
    strict = s >= threshold_for(yv, s, 0.0)
    per = " ".join(f"{f}={flagged[kv == f].mean():.3f}" for f in FAULTS)
    print(f"{name:10s} seed {seed} valAUC {best:.4f} best_epoch {best_epoch:2d} loss10 {curve[9][0]:.3f} "
          f"loss_end {curve[-1][0]:.3f} recall {flagged[yv == 1].mean():.3f} strict {strict[yv == 1].mean():.3f} {per} "
          f"dead {dead_channels(net, xv[:200])} {secs:.0f}s", flush=True)


def main():
    data = load(sys.argv[1])
    (x, y, k), (xv, yv, kv) = data["train"], data["val"]
    print(f"train {len(y)} runs ({y.sum()} faulty), validation {len(yv)} ({yv.sum()} faulty)")
    print("train signals:")
    signals(x, k)
    print("feature scale on train (mean, std, max abs):")
    for i, name in enumerate(FEATURES):
        col = x[:, :, i]
        print(f"  {name:18s} {col.mean():+.4f} {col.std():.4f} {col.abs().max():.2f}")

    mean = x.mean(dim=(0, 1, 3), keepdim=True)
    std = x.std(dim=(0, 1, 3), keepdim=True) + 1e-3
    configs = {
        "base": {},
        "lr1e-3": {"lr": 1e-3},
        "epochs60": {"epochs": 60},
        "standard": {"inputs": "standard"},
        "batchnorm": {"net_class": NormNet},
    }
    wanted = sys.argv[2].split(",") if len(sys.argv) > 2 else list(configs)
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    for name in wanted:
        how = dict(configs[name])
        a, b = (x, xv)
        if how.pop("inputs", None) == "standard":
            a, b = (x - mean) / std, (xv - mean) / std
        for seed in range(seeds):
            started = time.time()
            net, best, best_epoch, curve = train(a, y, b, yv, seed, **how)
            report(name, seed, net, best, best_epoch, curve, b, yv, kv, time.time() - started)


if __name__ == "__main__":
    main()
