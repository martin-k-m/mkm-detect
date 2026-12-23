"""Train on the train seeds, choose on the validation seeds, then score every other set.

    python -m qa.train --generator .work/quorum-trace --scores .work/scores.npz

This only writes scores. qa.report turns them into the results.
"""

import argparse
import itertools
import os
import time

import numpy as np
import torch

from . import runs
from .data import FAULTS, summarize
from .metrics import auc
from .model import Net, scores, train_cnn, train_gbt, train_logreg
from .seeds import QUICK, QUICK_TRAIN, QUICK_VAL, REAL, TRAIN, VAL

# Settings tried for the trees, chosen by validation AUC.
GBT_GRID = [
    dict(learning_rate=lr, max_leaf_nodes=leaves, max_iter=trees)
    for lr, leaves, trees in itertools.product((0.03, 0.1), (7, 15, 31), (100, 300))
]
# The LOFO models ("-without-X") are not needed on these sets.
MAIN_ONLY = ("test_healthy", "early_commit", "forgot_vote", "old_test")


def say(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def as_set(rows) -> dict:
    x = runs.stack(rows)
    kinds = np.array([r["kind"] for r in rows])
    return dict(
        x=torch.from_numpy(x), s=np.stack([summarize(a) for a in x]),
        y=(kinds != "healthy").astype(int), kind=kinds,
        rules=np.array([r["rules"] for r in rows]),
        digest={r["digest"] for r in rows},
    )


def without(part, fault):
    keep = np.flatnonzero(part["kind"] != fault)
    return dict(x=part["x"][keep], s=part["s"][keep], y=part["y"][keep])


def fit(tr, va, seeds, epochs, grid, tag=""):
    """Every learned model, as {name: [one predict function per training seed]}."""
    logreg = train_logreg(tr["s"], tr["y"], va["s"], va["y"])
    models = {"logreg" + tag: [lambda x, s, p=logreg: p(s)]}

    best = max(grid, key=lambda g: auc(va["y"], train_gbt(tr["s"], tr["y"], 0, **g)(va["s"])))
    say(f"trees{tag}: {best}")
    models["gbt" + tag] = [lambda x, s, p=train_gbt(tr["s"], tr["y"], k, **best): p(s) for k in range(seeds)]

    nets = []
    for k in range(seeds):
        net = train_cnn(tr["x"], tr["y"], va["x"], va["y"], k, epochs, log=lambda _: None)
        say(f"cnn{tag} seed {k}: validation AUC {auc(va['y'], scores(net, va['x'])):.3f}")
        nets.append(net)
    models["cnn" + tag] = [lambda x, s, net=net: scores(net, x) for net in nets]
    return models, best, nets


def score(models, x, s) -> dict:
    return {name: np.stack([p(x, s) for p in each]).astype(np.float32) for name, each in models.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--model", help="save the first CNN here, for qa.show")
    ap.add_argument("--quick", action="store_true", help="a few hundred runs, for CI")
    ap.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    train_seeds, val_seeds, sets = (QUICK_TRAIN, QUICK_VAL, QUICK) if args.quick else (TRAIN, VAL, REAL)
    seeds, lofo_seeds, epochs = (2, 1, 3) if args.quick else (10, 5, 30)
    grid = GBT_GRID[:2] if args.quick else GBT_GRID

    with runs.pool(args.threads) as ex:
        def load(part):
            return as_set([r for rows, _ in runs.chunks(ex, args.generator, part) for r in rows])

        tr, va = load(train_seeds), load(val_seeds)
        say(f"train {len(tr['y'])} runs ({tr['y'].sum()} faulty), validation {len(va['y'])} ({va['y'].sum()})")
        models, best, nets = fit(tr, va, seeds, epochs, grid)
        for fault in FAULTS:
            more, _, _ = fit(without(tr, fault), without(va, fault), lofo_seeds, epochs, grid, f"-without-{fault}")
            models |= more
        if args.model:
            # No threshold on validation is stored in the net, so store it here.
            from .metrics import threshold_for

            cut = threshold_for(va["y"], scores(nets[0], va["x"]))
            torch.save({"state": nets[0].state_dict(), "threshold": cut}, args.model)

        out = {"train/n": np.array([len(tr["y"]), tr["y"].sum()]), "train/gbt": np.array(str(best))}
        out["val/kind"] = va["kind"]
        out |= {f"val/{k}": v for k, v in score(models, va["x"], va["s"]).items()}

        # No run in a later set may repeat a training or validation run, or another one.
        seen = tr["digest"] | va["digest"]
        assert len(seen) == len(tr["y"]) + len(va["y"]), "a train or validation run repeats"

        for name, part in sets.items():
            use = {k: v for k, v in models.items() if name not in MAIN_ONLY or "-without-" not in k}
            keep = {"seed": [], "kind": [], "rules": [], "broken": [], "evidence": []}
            got = {k: [] for k in use}
            dropped = 0
            for rows, gone in runs.chunks(ex, args.generator, part.seeds, part.kind):
                dropped += gone
                for r in rows:
                    assert r["digest"] not in seen, f"seed {r['seed']} repeats an earlier run"
                    seen.add(r["digest"])
                    for key in keep:
                        keep[key].append(r[key])
                x = runs.stack(rows)
                s = np.stack([summarize(a) for a in x])
                for k, v in score(use, torch.from_numpy(x), s).items():
                    got[k].append(v)
            out |= {f"{name}/{k}": np.array(v) for k, v in keep.items()}
            out |= {f"{name}/{k}": np.concatenate(v, axis=1) for k, v in got.items()}
            out[f"{name}/dropped"] = np.array(dropped)
            say(f"{name}: {len(keep['seed'])} runs scored, {dropped} dropped")
            # The same faulty test runs with the fault taken out, as a control.
            if name == "test":
                wanted = {s for s, k in zip(keep["seed"], keep["kind"]) if k != "healthy"}
                twins = [r for rows, _ in runs.chunks(ex, args.generator, part.seeds, "healthy")
                         for r in rows if r["seed"] in wanted]
                x = runs.stack(twins)
                main_models = {k: v for k, v in models.items() if "-without-" not in k}
                out |= {f"twins/{k}": v for k, v in
                        score(main_models, torch.from_numpy(x), np.stack([summarize(a) for a in x])).items()}
                out["twins/rules"] = np.array([r["rules"] for r in twins])

        np.savez_compressed(args.scores, **out)
        say(f"wrote {args.scores}")


if __name__ == "__main__":
    main()
