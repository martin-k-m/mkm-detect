"""Train on the train seeds, choose on the validation seeds, report on the test seeds."""

import argparse
import gzip
import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .data import FAULTS, FEATURES, featurize, split_of, summarize
from .metrics import auc, report, threshold_for
from .model import scores, train_cnn, train_logreg
from .rules import violations


def _rows(path):
    """One row per trace. Workers get the raw lines, which are far smaller in
    memory than the parsed traces."""
    with ProcessPoolExecutor() as pool, gzip.open(path, "rt") as f:
        return list(pool.map(_one, f, chunksize=8))


# The rule sets compared, and how each is called.
RULES = {
    "rules": {},
    "rules_with_sent_messages": {"sent": True},
    "rules_with_sent_log_read_late": {"sent": True, "late": 1},
}


def _one(line):
    trace = json.loads(line)
    found = [violations(trace["ticks"], **how) for how in RULES.values()]
    return (trace["seed"], trace["kind"], trace["fired"], featurize(trace["ticks"]),
            [len(f) for f in found], [sorted({rule for _, rule, _ in f}) for f in found])


def stack(rows, drop):
    """Model inputs of these rows, with the inputs numbered in drop set to zero."""
    x = np.stack([r[3] for r in rows])
    x[:, :, drop] = 0
    return x


def load(path, drop=()):
    rows = _rows(path)
    total = len(rows)
    skipped = sum(k != "healthy" and not fired for _, k, fired, *_ in rows)
    # A fault that never changed anything leaves a healthy run with a faulty label.
    rows = [r for r in rows if r[1] == "healthy" or r[2]]
    parts = {}
    for name in ("train", "val", "test"):
        part = [r for r in rows if split_of(r[0], total) == name]
        kinds = np.array([r[1] for r in part])
        x = stack(part, drop)
        parts[name] = dict(
            seeds=[r[0] for r in part], kinds=kinds, y=(kinds != "healthy").astype(int),
            x=torch.from_numpy(x), s=np.stack([summarize(a) for a in x]),
            **{name: np.array([r[4][i] for r in part], dtype=float) for i, name in enumerate(RULES)},
            broken={name: [r[5][i] for r in part] for i, name in enumerate(RULES)},
        )
    unused = sum(split_of(r[0], total) == "unused" for r in rows)
    return parts, total, skipped, unused


def load_twins(path, test, drop=()):
    """The healthy version of every faulty test run: same seed, same schedule.
    A detector reacting to the fault should flag these no more than any healthy run."""
    rows = _rows(path)
    wanted = {s for s, y in zip(test["seeds"], test["y"]) if y}
    rows = [r for r in rows if r[0] in wanted]
    assert len(rows) == len(wanted), "twin file does not cover the test seeds"
    x = stack(rows, drop)
    return dict(x=torch.from_numpy(x), s=np.stack([summarize(a) for a in x]),
                **{name: np.array([r[4][i] for r in rows], dtype=float) for i, name in enumerate(RULES)})


def evaluate(va, te, val_score, test_score):
    cut = threshold_for(va["y"], val_score)
    out = report(te["y"], test_score >= cut, te["kinds"])
    out["auc"] = auc(te["y"], test_score)
    # The rules may raise no false alarms, so also compare at the strictest setting:
    # no false alarms on the validation seeds.
    strict = test_score >= threshold_for(va["y"], val_score, 0.0)
    out |= strictly(report(te["y"], strict, te["kinds"]))
    return out, cut


def strictly(rep):
    return {"strict_" + k: v for k, v in rep.items() if k != "precision"}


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
    ap.add_argument("--holdout-seeds", type=int, default=3)
    ap.add_argument("--raw-inputs", action="store_true",
                    help="train the CNN without scaling its inputs, as before")
    ap.add_argument("--without", default="",
                    help="comma-separated inputs the learned detectors do not get; the rules are unchanged")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    without = [name for name in args.without.split(",") if name]
    drop = [FEATURES.index(name) for name in without]
    parts, total, skipped, unused = load(args.data, drop)
    tr, va, te = parts["train"], parts["val"], parts["test"]
    res = {
        "runs_generated": total,
        "runs_dropped_fault_did_nothing": skipped,
        "runs_on_unused_seeds": unused,
        "inputs_the_models_did_not_get": without,
        "cnn_inputs_scaled": not args.raw_inputs,
        "test_runs_by_kind": {k: int((te["kinds"] == k).sum()) for k in ("healthy", *FAULTS)},
        "split": {k: {"runs": len(p["y"]), "faulty": int(p["y"].sum())} for k, p in parts.items()},
        "detectors": {},
    }

    tw = load_twins(args.twins, te, drop) if args.twins else None
    twin_rate = {}
    res["rules_fired_on_test"] = {}
    for name in RULES:
        flagged = te[name] > 0
        rep = report(te["y"], flagged, te["kinds"])
        res["detectors"][name] = rep | strictly(rep) | {"auc": auc(te["y"], te[name])}
        res["rules_fired_on_test"][name] = {
            kind: sorted({r for k, b in zip(te["kinds"], te["broken"][name]) if k == kind for r in b})
            for kind in ("healthy", *FAULTS)
        }
        if tw:
            twin_rate[name] = float((tw[name] > 0).mean())

    lr = train_logreg(tr["s"], tr["y"], va["s"], va["y"])
    res["detectors"]["logreg"], cut = evaluate(va, te, lr(va["s"]), lr(te["s"]))
    if tw:
        twin_rate["logreg"] = float((lr(tw["s"]) >= cut).mean())

    runs, rates = [], []
    for seed in range(args.seeds):
        net = train_cnn(tr["x"], tr["y"], va["x"], va["y"], seed, args.epochs,
                        standardise=not args.raw_inputs)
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
        rows = res["detectors"]
        res["unseen_fault_recall"] = {name: {f: rows[name]["recall_" + f] for f in FAULTS} for name in RULES}
        res["unseen_fault_false_alarms"] = {name: {f: rows[name]["false_alarm_rate"] for f in FAULTS}
                                            for name in RULES}
        for name in ("logreg", "cnn"):
            res["unseen_fault_recall"][name], res["unseen_fault_false_alarms"][name] = {}, {}
        healthy = te["y"] == 0
        for fault in FAULTS:
            a = subset(tr, tr["kinds"] != fault)
            b = subset(va, va["kinds"] != fault)
            held = te["kinds"] == fault
            lr = train_logreg(a["s"], a["y"], b["s"], b["y"])
            cut = threshold_for(b["y"], lr(b["s"]))
            res["unseen_fault_recall"]["logreg"][fault] = float((lr(te["s"][held]) >= cut).mean())
            res["unseen_fault_false_alarms"]["logreg"][fault] = float((lr(te["s"][healthy]) >= cut).mean())
            print(f"holding out {fault}")
            caught, false_alarms = [], []
            for seed in range(args.holdout_seeds):
                net = train_cnn(a["x"], a["y"], b["x"], b["y"], seed, args.epochs, log=lambda _: None,
                                standardise=not args.raw_inputs)
                cut = threshold_for(b["y"], scores(net, b["x"]))
                caught.append(float((scores(net, te["x"][held]) >= cut).mean()))
                false_alarms.append(float((scores(net, te["x"][healthy]) >= cut).mean()))
            res["unseen_fault_recall"]["cnn"][fault] = float(np.mean(caught))
            res["unseen_fault_false_alarms"]["cnn"][fault] = float(np.mean(false_alarms))

    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    (out / "results.md").write_text(table(res))
    print(table(res))


def table(res) -> str:
    cols = ["auc", "recall", "false_alarm_rate", "precision"] + ["recall_" + f for f in FAULTS]
    cols += ["strict_recall", "strict_false_alarm_rate"]
    head = ["AUC", "faults caught", "false alarms", "precision"] + list(FAULTS)
    head += ["strict: caught", "strict: false alarms"]
    split = res["split"]
    lines = [f"Runs: {res['runs_generated']} generated, {res['runs_dropped_fault_did_nothing']} dropped "
             f"(fault changed nothing), {res['runs_on_unused_seeds']} on unused seeds. "
             f"Train {split['train']['runs']}, validation {split['val']['runs']}, "
             f"test {split['test']['runs']} runs ({split['test']['faulty']} faulty).", "",
             "| detector | " + " | ".join(head) + " |", "|" + "---|" * (len(head) + 1)]
    for name, m in res["detectors"].items():
        lines.append(f"| {name} | " + " | ".join(f"{m[c]:.3f}" for c in cols) + " |")
    lines += ["", "Caught per fault at the strict setting (no false alarms on validation):", "",
              "| detector | " + " | ".join(FAULTS) + " |", "|" + "---|" * 5]
    for name, m in res["detectors"].items():
        lines.append(f"| {name} | " + " | ".join(f"{m['strict_recall_' + f]:.3f}" for f in FAULTS) + " |")
    if res["inputs_the_models_did_not_get"]:
        lines += ["", "The learned detectors did not get: " + ", ".join(res["inputs_the_models_did_not_get"]) + "."]
    if "flagged_after_removing_the_fault" in res:
        lines += ["", "Control: the faulty test seeds rerun with no fault. Share still flagged:", ""]
        lines += [f"- {k}: {v:.3f}" for k, v in res["flagged_after_removing_the_fault"].items()]
    if "unseen_fault_recall" in res:
        lines += ["", "Faults caught when that kind was left out of training and validation, with the false alarm",
                  "rate in brackets. The rules were written knowing all four faults, and so were the model inputs.", "",
                  "| detector | " + " | ".join(FAULTS) + " |", "|" + "---|" * 5]
        alarms = res["unseen_fault_false_alarms"]
        for name, m in res["unseen_fault_recall"].items():
            lines.append(f"| {name} | " + " | ".join(f"{m[f]:.3f} ({alarms[name][f]:.3f})" for f in FAULTS) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
