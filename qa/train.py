"""Train on the train seeds, choose on the validation seeds, report on the test seeds."""

import argparse
import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .data import FAULTS, featurize, read_traces, split_of, summarize
from .metrics import auc, report, threshold_for
from .model import scores, train_cnn, train_logreg
from .rules import violations


def _one(trace):
    found = violations(trace["ticks"])
    return (trace["seed"], trace["kind"], trace["fired"], featurize(trace["ticks"]),
            len(found), sorted({rule for _, rule, _ in found}))


def load(path):
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_one, read_traces(path), chunksize=8))
    total = len(rows)
    skipped = sum(k != "healthy" and not fired for _, k, fired, *_ in rows)
    # A fault that never changed anything leaves a healthy run with a faulty label.
    rows = [r for r in rows if r[1] == "healthy" or r[2]]
    parts = {}
    for name in ("train", "val", "test"):
        part = [r for r in rows if split_of(r[0], total) == name]
        kinds = np.array([r[1] for r in part])
        x = np.stack([r[3] for r in part])
        parts[name] = dict(
            seeds=[r[0] for r in part], kinds=kinds, y=(kinds != "healthy").astype(int),
            x=torch.from_numpy(x), s=np.stack([summarize(a) for a in x]),
            rules=np.array([r[4] for r in part], dtype=float),
            broken=[r[5] for r in part],
        )
    return parts, total, skipped


def load_twins(path, test):
    """The healthy version of every faulty test run: same seed, same schedule.
    A detector reacting to the fault should flag these no more than any healthy run."""
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_one, read_traces(path), chunksize=8))
    wanted = {s for s, y in zip(test["seeds"], test["y"]) if y}
    rows = [r for r in rows if r[0] in wanted]
    assert len(rows) == len(wanted), "twin file does not cover the test seeds"
    x = np.stack([r[3] for r in rows])
    return dict(x=torch.from_numpy(x), s=np.stack([summarize(a) for a in x]),
                rules=np.array([r[4] for r in rows], dtype=float))


def evaluate(va, te, val_score, test_score):
    cut = threshold_for(va["y"], val_score)
    out = report(te["y"], test_score >= cut, te["kinds"])
    out["auc"] = auc(te["y"], test_score)
    # The rules raise no false alarms, so also compare at the strictest setting:
    # no false alarms on the validation seeds.
    strict = test_score >= threshold_for(va["y"], val_score, 0.0)
    out["strict_recall"] = float(strict[te["y"] == 1].mean())
    out["strict_false_alarm_rate"] = float(strict[te["y"] == 0].mean())
    return out, cut


def subset(part, keep):
    idx = np.flatnonzero(keep)
    return dict(x=part["x"][idx], s=part["s"][idx], y=part["y"][idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--twins", help="the test seeds again with no fault injected")
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--no-holdout", action="store_true")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    parts, total, skipped = load(args.data)
    tr, va, te = parts["train"], parts["val"], parts["test"]
    res = {
        "runs_generated": total,
        "runs_dropped_fault_did_nothing": skipped,
        "split": {k: {"runs": len(p["y"]), "faulty": int(p["y"].sum())} for k, p in parts.items()},
        "detectors": {},
    }

    tw = load_twins(args.twins, te) if args.twins else None
    twin_rate = {}
    flagged = te["rules"] > 0
    res["detectors"]["rules"] = report(te["y"], flagged, te["kinds"]) | {
        "auc": auc(te["y"], te["rules"]),
        "strict_recall": float(flagged[te["y"] == 1].mean()),
        "strict_false_alarm_rate": float(flagged[te["y"] == 0].mean()),
    }
    res["rules_fired_on_test"] = {
        kind: sorted({r for k, b in zip(te["kinds"], te["broken"]) if k == kind for r in b})
        for kind in ("healthy", *FAULTS)
    }

    if tw:
        twin_rate["rules"] = float((tw["rules"] > 0).mean())

    lr = train_logreg(tr["s"], tr["y"], va["s"], va["y"])
    res["detectors"]["logreg"], cut = evaluate(va, te, lr(va["s"]), lr(te["s"]))
    if tw:
        twin_rate["logreg"] = float((lr(tw["s"]) >= cut).mean())

    runs, rates = [], []
    for seed in range(args.seeds):
        net = train_cnn(tr["x"], tr["y"], va["x"], va["y"], seed, args.epochs)
        metrics, cut = evaluate(va, te, scores(net, va["x"]), scores(net, te["x"]))
        runs.append(metrics)
        if tw:
            rates.append(float((scores(net, tw["x"]) >= cut).mean()))
        if seed == 0:
            torch.save({"state": net.state_dict(), "threshold": cut}, out / "cnn.pt")
    res["detectors"]["cnn"] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    res["cnn_each_training_seed"] = runs
    if tw:
        twin_rate["cnn"] = float(np.mean(rates))
        res["flagged_after_removing_the_fault"] = twin_rate

    # Can a detector catch a kind of fault it never saw in training?
    if not args.no_holdout:
        res["unseen_fault_recall"] = {"rules": {f: res["detectors"]["rules"]["recall_" + f] for f in FAULTS},
                                      "logreg": {}, "cnn": {}}
        for fault in FAULTS:
            a = subset(tr, tr["kinds"] != fault)
            b = subset(va, va["kinds"] != fault)
            held = te["kinds"] == fault
            lr = train_logreg(a["s"], a["y"], b["s"], b["y"])
            cut = threshold_for(b["y"], lr(b["s"]))
            res["unseen_fault_recall"]["logreg"][fault] = float((lr(te["s"][held]) >= cut).mean())
            print(f"holding out {fault}")
            net = train_cnn(a["x"], a["y"], b["x"], b["y"], 0, args.epochs, log=lambda _: None)
            cut = threshold_for(b["y"], scores(net, b["x"]))
            res["unseen_fault_recall"]["cnn"][fault] = float((scores(net, te["x"][held]) >= cut).mean())

    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    (out / "results.md").write_text(table(res))
    print(table(res))


def table(res) -> str:
    cols = ["auc", "recall", "false_alarm_rate", "precision"] + ["recall_" + f for f in FAULTS]
    cols += ["strict_recall", "strict_false_alarm_rate"]
    head = ["AUC", "faults caught", "false alarms", "precision"] + list(FAULTS)
    head += ["strict: caught", "strict: false alarms"]
    lines = [f"Runs: {res['runs_generated']} generated, {res['runs_dropped_fault_did_nothing']} dropped "
             f"(fault changed nothing). Test: {res['split']['test']['runs']} runs, "
             f"{res['split']['test']['faulty']} faulty.", "",
             "| detector | " + " | ".join(head) + " |", "|" + "---|" * (len(head) + 1)]
    for name, m in res["detectors"].items():
        lines.append(f"| {name} | " + " | ".join(f"{m[c]:.3f}" for c in cols) + " |")
    if "flagged_after_removing_the_fault" in res:
        lines += ["", "Control: the faulty test seeds rerun with no fault. Share still flagged:", ""]
        lines += [f"- {k}: {v:.3f}" for k, v in res["flagged_after_removing_the_fault"].items()]
    if "unseen_fault_recall" in res:
        lines += ["", "Faults caught when that kind was left out of training:", "",
                  "| detector | " + " | ".join(FAULTS) + " |", "|" + "---|" * 5]
        for name, m in res["unseen_fault_recall"].items():
            lines.append(f"| {name} | " + " | ".join(f"{m[f]:.3f}" for f in FAULTS) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
