"""A few clear metrics for a yes/no detector."""

import numpy as np


def auc(y, score) -> float:
    """Chance that a faulty run scores above a healthy one; ties count half."""
    pos, neg = score[y == 1], np.sort(score[y == 0])
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    below = np.searchsorted(neg, pos, "left")
    ties = np.searchsorted(neg, pos, "right") - below
    return float((below + 0.5 * ties).sum() / (len(pos) * len(neg)))


def threshold_for(y, score, max_false_alarms=0.05) -> float:
    """Lowest threshold that keeps false alarms on healthy runs within budget."""
    neg = np.sort(score[y == 0])[::-1]
    allowed = int(np.floor(max_false_alarms * len(neg)))
    return float(np.nextafter(neg[allowed], np.inf))


def report(y, flagged, kinds) -> dict:
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    out = {
        "recall": tp / max(1, int((y == 1).sum())),
        "precision": tp / max(1, tp + fp),
        "false_alarm_rate": fp / max(1, int((y == 0).sum())),
    }
    for kind in sorted(set(kinds) - {"healthy"}):
        out["recall_" + kind] = float(flagged[kinds == kind].mean())
    return out
