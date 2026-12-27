"""Look at one run: python -m qa.show TRACE_FILE [--model results/cnn.pt]"""

import argparse

import torch

from .data import featurize, read_traces
from .model import Net, scores
from .rules import violations

ROLES = ("follower", "candidate", "leader")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--model", default="results/cnn.pt")
    args = ap.parse_args()
    for trace in read_traces(args.trace):
        ticks = trace["ticks"]
        if trace["kind"] == "healthy":
            what = "nothing (a healthy run)"
        elif not trace["fired"]:
            what = f"{trace['kind']}, which changed nothing in this run"
        else:
            what = f"{trace['kind']}, first effect at tick {trace['fault_tick']}"
        print(f"seed {trace['seed']}: injected = {what}")
        announced = set()  # a cut-off old leader keeps calling itself leader
        for t, tick in enumerate(ticks):
            for i, s in enumerate(tick["n"]):
                if s[6]:
                    print(f"  tick {t:3d}: node {i + 1} restarted (term {s[1]}, log length {s[4]})")
                if s[0] == 2 and (i + 1, s[1]) not in announced:
                    announced.add((i + 1, s[1]))
                    print(f"  tick {t:3d}: node {i + 1} is leader for term {s[1]}")
        print(f"  rules on delivered messages only: {len(violations(ticks))} violations")
        found = violations(ticks, sent=True)
        print(f"  rules with sent replies too: {len(found)} violations")
        first = {}
        for t, rule, node in found:
            first.setdefault(rule, (t, node))
        for rule, (t, node) in first.items():
            print(f"    first {rule}: tick {t}, node {node}")
        try:
            saved = torch.load(args.model, weights_only=True)
        except FileNotFoundError:
            print(f"  cnn: no verdict, there is no model at {args.model}. ./run.sh trains one.")
            continue
        x = torch.from_numpy(featurize(ticks))[None]
        net = Net(x.shape[2])
        net.load_state_dict(saved["state"])
        score = float(scores(net, x)[0])
        verdict = "FAULTY" if score >= saved["threshold"] else "looks healthy"
        print(f"  cnn: score {score:.2f}, threshold {saved['threshold']:.2f} -> {verdict}")


if __name__ == "__main__":
    main()
