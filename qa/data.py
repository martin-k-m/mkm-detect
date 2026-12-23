"""Load traces, split them by seed, turn them into numbers."""

import gzip
import json

import numpy as np

NODES = 5
FAULTS = ("amnesia", "lost_tail", "false_ack", "corrupt_entry")

# Message type numbers from quorum's internal/raft/types.go.
VOTE, VOTE_RESP, APP, APP_RESP = 2, 3, 4, 5

FEATURES = (
    "follower candidate leader up restarted term_step vote_changed voted_self "
    "commit_step last_step term_gap commit_gap last_gap sent_app got_app "
    "sent_ack sent_reject sent_vote sent_grant claimed_gap claimed checksum_mismatch "
    "len_low len_high"
).split()


def split_of(seed: int, total: int) -> str:
    """By seed range. With 6000 runs: 0-2399 train, 2400-2999 validation,
    3000-4999 unused, 5000-5999 test.

    The unused seeds were test sets of earlier versions. Changes were made after
    looking at them, so they are not used to score again."""
    if seed < total * 2 // 5:
        return "train"
    if seed < total // 2:
        return "val"
    if seed < total * 5 // 6:
        return "unused"
    return "test"


def read_traces(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def _squash(x):
    """Keep sign and small differences, flatten large ones."""
    return np.sign(x) * np.log1p(abs(x)) / 3.0


def featurize(ticks) -> np.ndarray:
    """Ticks -> [nodes, features, time]. Takes ticks only, never the label."""
    out = np.zeros((NODES, len(FEATURES), len(ticks)), dtype=np.float32)
    col = {name: i for i, name in enumerate(FEATURES)}
    prev = [[0] * 7 for _ in range(NODES)]
    first_seen = {}  # log index -> (term, checksum) first committed anywhere
    for t, tick in enumerate(ticks):
        state = tick["n"]
        max_term = max(s[1] for s in state)
        max_commit = max(s[3] for s in state)
        max_last = max(s[4] for s in state)
        for i, (role, term, vote, commit, last, up, restarted) in enumerate(state):
            row = out[i, :, t]
            row[role] = 1
            row[col["up"]] = up
            row[col["restarted"]] = restarted
            row[col["term_step"]] = _squash(term - prev[i][1])
            row[col["vote_changed"]] = vote != prev[i][2]
            row[col["voted_self"]] = vote == i + 1
            row[col["commit_step"]] = _squash(commit - prev[i][3])
            row[col["last_step"]] = _squash(last - prev[i][4])
            row[col["term_gap"]] = _squash(term - max_term)
            row[col["commit_gap"]] = _squash(commit - max_commit)
            row[col["last_gap"]] = _squash(last - max_last)
        seen_len = set()
        for typ, src, dst, _term, _idx, _lt, _commit, match, reject, _n, length in tick["m"]:
            s, d = out[src - 1, :, t], out[dst - 1, :, t]
            # The receiver's log just before delivery, against last tick's end.
            step = _squash(length - prev[dst - 1][4])
            low, high = col["len_low"], col["len_high"]
            d[low] = step if dst not in seen_len else min(d[low], step)
            d[high] = step if dst not in seen_len else max(d[high], step)
            seen_len.add(dst)
            if typ == APP:
                s[col["sent_app"]] += 0.25
                d[col["got_app"]] += 0.25
            elif typ == APP_RESP and reject:
                s[col["sent_reject"]] += 0.25
            elif typ == APP_RESP:
                s[col["sent_ack"]] += 0.25
                gap = _squash(match - state[src - 1][4])
                if not s[col["claimed"]] or gap > s[col["claimed_gap"]]:
                    s[col["claimed_gap"]] = gap
                s[col["claimed"]] = 1
            elif typ == VOTE:
                s[col["sent_vote"]] += 0.25
            elif typ == VOTE_RESP and not reject:
                s[col["sent_grant"]] += 0.25
        for node, index, term, checksum in tick["c"]:
            if first_seen.setdefault(index, (term, checksum)) != (term, checksum):
                out[node - 1, col["checksum_mismatch"], t] = 1
        prev = state
    return out


def summarize(x: np.ndarray) -> np.ndarray:
    """One row per run for logistic regression: mean, max, min of each feature."""
    return np.concatenate([x.mean(axis=(0, 2)), x.max(axis=(0, 2)), x.min(axis=(0, 2))])
