"""Turn the scores written by qa.train into results.json and results.md.

    python -m qa.report --scores .work/scores.npz --out results
"""

import argparse
import json
import pathlib

import numpy as np

from .data import FAULTS
from .metrics import threshold_for
from .runs import EVIDENCE, RULE_NAMES, RULES
from .seeds import NEW_FAULTS
from .stats import BINS, auc_interval, bins_at, ece, platt, precision, rate, shift_prior, sigmoid

LEARNED = ("logreg", "gbt", "cnn")
METHODS = (*RULES, *LEARNED)
# Where each learned model raises an alarm. A rule alarms when anything breaks.
POINTS = {
    "val5": "at most 5% false alarms on the 300 healthy validation runs",
    "strict": "no false alarm on the healthy validation runs",
    "low": "1 false alarm in 1000 on 20000 healthy calibration runs",
}
PREVALENCES = (0.01, 0.001, 0.0001)


class Scores:
    """Flags per method, with thresholds chosen on validation or calibration runs."""

    def __init__(self, npz):
        self.z = npz

    def raw(self, part, method, tag=""):
        """[training seeds, runs]. For rules, the number of broken properties."""
        if method in RULES:
            return self.z[f"{part}/rules"][:, list(RULES).index(method)][None].astype(float)
        return self.z[f"{part}/{method}{tag}"].astype(float)

    def thresholds(self, method, point, fault=None):
        """One per training seed. With `fault`, the model trained without it."""
        if method in RULES:
            return np.array([0.5])
        tag = f"-without-{fault}" if fault else ""
        if point == "low":
            healthy = self.raw("calib_healthy", method, tag)
            return np.array([threshold_for(np.zeros(len(s)), s, 0.001) for s in healthy])
        y = (self.z["val/kind"] != "healthy").astype(int)
        keep = self.z["val/kind"] != fault
        budget = 0.05 if point == "val5" else 0.0
        return np.array([threshold_for(y[keep], s[keep], budget) for s in self.raw("val", method, tag)])

    def flags(self, part, method, point, fault=None):
        tag = f"-without-{fault}" if fault and method not in RULES else ""
        return self.raw(part, method, tag) >= self.thresholds(method, point, fault)[:, None]


def headline(sc) -> dict:
    kind = sc.z["test/kind"]
    y = (kind != "healthy").astype(int)
    out = {}
    for m in METHODS:
        points = {}
        for point in POINTS if m in LEARNED else ("low",):
            caught = sc.flags("test", m, point)[:, y == 1]
            alarms = sc.flags("test_healthy", m, point)
            per_fault = {f: rate(sc.flags("test", m, point)[:, kind == f]) for f in FAULTS}
            per_fault |= {f: rate(sc.flags(f, m, point)) for f in NEW_FAULTS}
            each = caught.mean(axis=1)
            points[point] = {
                "caught": rate(caught),
                "caught_worst_and_best_seed": [float(each.min()), float(each.max())],
                "false_alarms": rate(alarms),
                "false_alarm_count": float(alarms.sum(axis=1).mean()),
                "precision": {str(p): precision(caught, alarms, p) for p in PREVALENCES},
                "per_fault": per_fault,
            }
        out[m] = {"auc": auc_interval(y, sc.raw("test", m)), "points": points}
    return out


def unseen(sc) -> dict:
    """Recall on a fault the model never saw: left out of training, or brand new."""
    kind = sc.z["test/kind"]
    out = {}
    for m in METHODS:
        out[m] = {}
        for point in ("val5", "low"):
            rows = {}
            for f in FAULTS:
                flags = sc.flags("test", m, point, fault=f)
                rows[f] = {"caught": rate(flags[:, kind == f]), "false_alarms": rate(flags[:, kind == "healthy"])}
            for f in NEW_FAULTS:  # the usual models: none was trained on these
                rows[f] = {"caught": rate(sc.flags(f, m, point)),
                           "false_alarms": rate(sc.flags("test_healthy", m, point))}
            out[m][point] = rows
    return out


def calibration(sc) -> dict:
    y_cal = (sc.z["calib/kind"] != "healthy").astype(int)
    y = (sc.z["test/kind"] != "healthy").astype(int)
    out = {"calibration_runs_faulty_share": float(y_cal.mean()), "bin_edges": list(BINS)}
    for m in LEARNED:
        rows = []
        for cal, test, healthy in zip(sc.raw("calib", m), sc.raw("test", m), sc.raw("test_healthy", m)):
            a, b = platt(y_cal, cal)
            at = 0.001
            p_faulty = shift_prior(test[y == 1], a, b, y_cal.mean(), at)
            p_healthy = shift_prior(healthy, a, b, y_cal.mean(), at)
            over = [float((p_faulty > 0.5).mean()), float((p_healthy > 0.5).mean())]
            rows.append({
                "ece_uncalibrated": ece(y, sigmoid(test)),
                "ece_platt": ece(y, sigmoid(a * test + b)),
                "bins": bins_at(p_faulty, p_healthy, at),
                "over_half": over,
                # The share of runs a perfect forecaster would give a mean of 0.001.
                "mean_stated": float(at * p_faulty.mean() + (1 - at) * p_healthy.mean()),
            })
        bins = np.mean([r["bins"] for r in rows], axis=0)
        flagged_faulty = float(np.mean([r["over_half"][0] for r in rows]))
        flagged_healthy = float(np.mean([r["over_half"][1] for r in rows]))
        total = 0.001 * flagged_faulty + 0.999 * flagged_healthy
        out[m] = {
            "ece_uncalibrated": float(np.mean([r["ece_uncalibrated"] for r in rows])),
            "ece_platt": float(np.mean([r["ece_platt"] for r in rows])),
            "at_1_in_1000": {
                "mean_stated": float(np.mean([r["mean_stated"] for r in rows])),
                "over_half_recall": flagged_faulty,
                "over_half_precision": 0.001 * flagged_faulty / total if total else None,
                "bins": [{"runs": float(w), "faulty": float(f / w), "stated": float(s / w)} if w else None
                         for w, f, s in bins],
            },
        }
    return out


# How to split each fault's runs by how much the trace shows.
SPLITS = {
    "amnesia": ("entries_missing", [(0, 0, "no log entry seen missing"), (1, 2, "1 or 2 entries missing"),
                                    (3, 10**9, "3 or more missing")]),
    "lost_tail": ("entries_missing", [(0, 0, "no log entry seen missing"), (1, 2, "1 or 2 entries missing"),
                                      (3, 10**9, "3 or more missing")]),
    "false_ack": ("false_claims", [(0, 0, "no delivered reply claims more than the log holds"),
                                   (1, 3, "1 to 3 such replies"), (4, 10**9, "4 or more")]),
    "corrupt_entry": ("checksum_flags", [(1, 2, "1 or 2 checksum differences"), (3, 10**9, "3 or more")]),
    "early_commit": ("rules_broken", [(0, 0, "no delivered-message rule broke"), (1, 10**9, "a rule broke")]),
}


def errors(sc) -> dict:
    z = sc.z
    out = {}
    for point in ("val5", "low"):
        caught = {m: {p: sc.flags(p, m, point).mean(axis=0) for p in ("test", "early_commit")} for m in METHODS}
        splits = {}
        for fault, (what, groups) in SPLITS.items():
            part = fault if fault in NEW_FAULTS else "test"
            here = z[f"{part}/kind"] == fault
            if what == "rules_broken":
                value = z[f"{part}/rules"][:, 0]
            else:
                value = z[f"{part}/evidence"][:, EVIDENCE.index(what)]
            splits[fault] = []
            for low, high, label in groups:
                pick = here & (value >= low) & (value <= high)
                splits[fault].append({"group": label, "runs": int(pick.sum()),
                                      "caught": {m: float(caught[m][part][pick].mean()) if pick.any() else None
                                                 for m in METHODS}})
        kind = z["test/kind"]
        missed = (kind != "healthy") & (z["test/rules"][:, 0] == 0)
        alarms = {}
        healthy = z["test_healthy/evidence"]
        for m in LEARNED:
            f = sc.flags("test_healthy", m, point).mean(axis=0)
            alarms[m] = {name: {"false_alarm_runs": float(np.average(healthy[:, i], weights=f)) if f.sum() else None,
                                "all_healthy_runs": float(healthy[:, i].mean())}
                         for i, name in enumerate(EVIDENCE) if name in ("restarts", "terms", "entries_missing")}
        out[point] = {
            "by_evidence": splits,
            "missed_by_delivered_rules": {
                "runs": int(missed.sum()),
                "by_kind": {f: int((missed & (kind == f)).sum()) for f in FAULTS},
                "of_those_caught_by": {m: float(caught[m]["test"][missed].mean()) if missed.any() else None
                                       for m in LEARNED},
            },
            "what_false_alarms_look_like": alarms,
        }
    return out


def rules_fired(z) -> dict:
    """For each kind of run, the share in which each property was broken."""
    out = {}
    for i, variant in enumerate(RULES):
        out[variant] = {}
        for part, kind in [("test", "healthy"), ("test_healthy", "healthy"), *[("test", f) for f in FAULTS],
                           *[(f, f) for f in NEW_FAULTS]]:
            mask = z[f"{part}/broken"][:, i][z[f"{part}/kind"] == kind]
            label = "healthy (100000 runs)" if part == "test_healthy" else kind
            shares = {name: float(((mask >> bit) & 1).mean()) for bit, name in enumerate(RULE_NAMES)}
            out[variant][label] = {k: v for k, v in shares.items() if v}
    return out


def results(npz) -> dict:
    sc = Scores(npz)
    z = sc.z
    parts = ("calib", "calib_healthy", "test", "test_healthy", "early_commit", "forgot_vote", "old_test")
    out = {
        "train_runs": int(z["train/n"][0]),
        "validation_runs": int(len(z["val/kind"])),
        "trees_settings": str(z["train/gbt"]),
        "training_seeds": {m: int(len(z[f"test/{m}"])) for m in LEARNED},
        "training_seeds_with_a_fault_left_out": {m: int(len(z[f"test/{m}-without-{FAULTS[0]}"])) for m in LEARNED},
        "sets": {p: {"scored": int(len(z[f"{p}/kind"])), "dropped": int(z[f"{p}/dropped"]),
                     "by_kind": {str(k): int(n) for k, n in zip(*np.unique(z[f"{p}/kind"], return_counts=True))}}
                 for p in parts},
        "points": POINTS,
        "methods": headline(sc),
        "unseen": unseen(sc),
        "calibration": calibration(sc),
        "errors": errors(sc),
        "rules_fired": rules_fired(z),
    }
    # The same faulty test runs with the fault removed.
    out["fault_removed_still_flagged"] = {}
    for m in METHODS:
        if m in RULES:
            score = z["twins/rules"][:, list(RULES).index(m)][None]
        else:
            score = z[f"twins/{m}"]
        out["fault_removed_still_flagged"][m] = {
            point: float((score >= sc.thresholds(m, point)[:, None]).mean()) for point in ("val5", "low")}
    old_kind = z["old_test/kind"]
    out["old_test_seeds"] = {
        m: {"caught": rate(sc.flags("old_test", m, "val5")[:, old_kind != "healthy"]),
            "false_alarms": rate(sc.flags("old_test", m, "val5")[:, old_kind == "healthy"])}
        for m in METHODS}
    return out


def pct(value, digits=1):
    return "-" if value is None else f"{100 * value:.{digits}f}"


def ci(triple, digits=1):
    """'90.8 (88.0 to 93.3)', in percent."""
    value, low, high = triple
    if value is None:
        return "-"
    return f"{pct(value, digits)} ({pct(low, digits)} to {pct(high, digits)})"


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *["| " + " | ".join(str(c) for c in row) + " |" for row in rows], ""]


def markdown(res) -> str:
    m = res["methods"]
    sets = res["sets"]
    kinds = (*FAULTS, *NEW_FAULTS)
    lines = [
        "# Results", "",
        "Written by `python -m qa.report`. All shares are percentages with 95% intervals.", "",
        f"Train {res['train_runs']} runs, validation {res['validation_runs']}. "
        f"Test: {sets['test']['scored']} mixed runs, {sets['test_healthy']['scored']} healthy runs, "
        f"{sets['early_commit']['scored']} early_commit and {sets['forgot_vote']['scored']} forgot_vote runs. "
        f"Trees: `{res['trees_settings']}`.", "",
        "## Headline", "",
        "Caught: share of faulty mixed test runs. False alarms: measured on the healthy test runs.", "",
    ]
    rows = []
    for name, d in m.items():
        low, val5 = d["points"]["low"], d["points"].get("val5")
        rows.append([name, ci(d["auc"]), ci(val5["caught"]) if val5 else "same", ci(val5["false_alarms"], 2) if val5 else "same",
                     ci(low["caught"]), ci(low["false_alarms"], 3)])
    lines += md_table(["method", "AUC x100", "caught, 5% point", "false alarms, 5% point",
                       "caught, 0.1% point", "false alarms, 0.1% point"], rows)

    lines += ["## Precision when faults are rare", "",
              "Share of alarms that are real. 1 in 1000 means one run in a thousand is faulty, with the test mix of faults.", ""]
    rows = []
    for name, d in m.items():
        for point, v in d["points"].items():
            rows.append([name, "any rule" if len(d["points"]) == 1 else point,
                         *[ci(v["precision"][str(p)]) for p in PREVALENCES]])
    lines += md_table(["method", "alarm point", "1 in 100", "1 in 1000", "1 in 10000"], rows)

    lines += ["## Caught by kind of fault", "",
              "All models were trained on the first four kinds only. early_commit and forgot_vote are new.", ""]
    for point in ("val5", "low"):
        lines += [f"Alarm point `{point}`: {res['points'][point]}. Rules: any broken property.", ""]
        rows = [[name, *[ci(d["points"].get(point, d["points"]["low"])["per_fault"][f]) for f in kinds]]
                for name, d in m.items()]
        lines += md_table(["method", *kinds], rows)

    lines += ["## Leave one fault type out", "",
              "For the first four columns the model was trained and tuned without that kind. The last two are the new",
              "kinds, which no model saw. Rules are not trained. False alarms are in square brackets.", ""]
    for point in ("val5", "low"):
        lines += [f"Alarm point `{point}`.", ""]
        rows = [[name, *[f"{ci(d[point][f]['caught'])} [{pct(d[point][f]['false_alarms'][0], 1 if point == 'val5' else 2)}]"
                         for f in kinds]] for name, d in res["unseen"].items()]
        lines += md_table(["method", *[f"{f}" for f in kinds]], rows)

    cal = res["calibration"]
    lines += ["## Calibration", "",
              f"Platt scaling fitted on {sets['calib']['scored']} calibration runs "
              f"({pct(cal['calibration_runs_faulty_share'])}% faulty). ECE is on the mixed test runs, in percentage points.",
              "The 1 in 1000 columns shift each probability to that fault rate, then use the faulty test runs and",
              "the healthy test runs weighted to match.", ""]
    rows = []
    for name in LEARNED:
        c, r = cal[name], cal[name]["at_1_in_1000"]
        rows.append([name, pct(c["ece_uncalibrated"]), pct(c["ece_platt"]), pct(r["mean_stated"], 3),
                     pct(r["over_half_recall"]), pct(r["over_half_precision"])])
    lines += md_table(["model", "ECE before", "ECE after", "mean stated at 1 in 1000 (true 0.100)",
                       "faulty runs given over 50%", "of runs given over 50%, faulty"], rows)
    labels = ["under 0.1%", "0.1 to 1%", "1 to 10%", "10 to 50%", "50 to 90%", "over 90%"]
    lines += ["Reliability at 1 in 1000: for each stated probability, the share that really is faulty.", ""]
    rows = []
    for name in LEARNED:
        for label, b in zip(labels, cal[name]["at_1_in_1000"]["bins"]):
            if b:
                rows.append([name, label, pct(b["runs"], 3), pct(b["stated"], 3), pct(b["faulty"], 3)])
    lines += md_table(["model", "stated", "share of all runs", "mean stated", "really faulty"], rows)

    lines += ["## Error analysis", ""]
    for point in ("val5", "low"):
        e = res["errors"][point]
        lines += [f"Alarm point `{point}`. Caught, by how much the trace shows:", ""]
        rows = [[f, g["group"], g["runs"], *[pct(g["caught"][x]) for x in METHODS]]
                for f, groups in e["by_evidence"].items() for g in groups]
        lines += md_table(["fault", "runs where", "n", *METHODS], rows)
        miss = e["missed_by_delivered_rules"]
        lines += [f"The delivered-message rules miss {miss['runs']} faulty mixed test runs "
                  f"({', '.join(f'{k} {v}' for k, v in miss['by_kind'].items() if v)}). Of those, caught by: "
                  + ", ".join(f"{k} {pct(v)}%" for k, v in miss["of_those_caught_by"].items()) + ".", ""]
        lines += ["What the false alarms look like, against all healthy test runs (mean per run):", ""]
        rows = [[name, *[f"{v[k]['false_alarm_runs']:.2f} / {v[k]['all_healthy_runs']:.2f}"
                         if v[k]["false_alarm_runs"] is not None else "-"
                         for k in ("restarts", "terms", "entries_missing")]]
                for name, v in e["what_false_alarms_look_like"].items()]
        lines += md_table(["model", "restarts", "highest term", "entries missing"], rows)

    lines += ["## Which property broke", "", "Share of runs, delivered messages only.", ""]
    rows = [[kind, ", ".join(f"{k} {pct(v, 3 if 'healthy' in kind else 1)}" for k, v in broken.items()) or "none"]
            for kind, broken in res["rules_fired"]["rules"].items()]
    lines += md_table(["runs", "properties broken"], rows)

    lines += ["## Controls", "", "Faulty test seeds rerun with no fault, share still flagged:", ""]
    lines += md_table(["method", "val5", "low"],
                      [[k, pct(v["val5"], 2), pct(v["low"], 2)] for k, v in res["fault_removed_still_flagged"].items()])
    lines += ["The new models on the previous version's test seeds (5000 to 5999), at the 5% point:", ""]
    lines += md_table(["method", "caught", "false alarms"],
                      [[k, ci(v["caught"]), ci(v["false_alarms"], 2)] for k, v in res["old_test_seeds"].items()])
    return "\n".join(lines).rstrip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(args.scores) as npz:
        res = results({k: npz[k] for k in npz.files})
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "results.md").write_text(markdown(res))
    print(markdown(res))


if __name__ == "__main__":
    main()
