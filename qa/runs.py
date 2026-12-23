"""Get runs from the simulator and turn each into numbers, without storing traces."""

import gzip
import hashlib
import json
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

import numpy as np

from .data import APP_RESP, featurize
from .rules import violations

# The rule sets compared, and how each is called.
RULES = {
    "rules": {},
    "rules_with_sent_messages": {"sent": True},
    "rules_with_sent_log_read_late": {"sent": True, "late": 1},
}

# Every property violations() can report. Bit i of a run's "broken" mask is RULE_NAMES[i].
RULE_NAMES = (
    "two_leaders_in_one_term", "leader_missing_committed_entries", "term_went_back",
    "vote_changed_in_term", "commit_went_back", "log_shorter_after_restart",
    "leader_log_shrank", "acked_entries_it_never_had", "committed_without_a_majority",
    "sent_ack_beyond_log", "committed_entries_disagree",
)

# What a monitor could see of the fault, used to explain misses. Never a model input
# (fault_tick comes from the simulator itself).
EVIDENCE = ("false_claims", "checksum_flags", "entries_missing", "restarts", "terms", "fault_tick")


def evidence(ticks) -> list[float]:
    """Plain counts of the signs a fault can leave in the trace."""
    claims, flags, missing, restarts, terms = 0, 0, 0, 0, 0
    first_seen = {}
    prev = None
    for tick in ticks:
        state = tick["n"]
        before = {}  # receiver -> its log length before its first delivery this tick
        for m in tick["m"]:
            before.setdefault(m[2], m[10])
            # An accepted reply claiming more than the sender's log holds now.
            if m[0] == APP_RESP and not m[8] and m[7] > state[m[1] - 1][4]:
                claims += 1
        for node, index, term, checksum in tick["c"]:
            flags += first_seen.setdefault(index, (term, checksum)) != (term, checksum)
        for i, s in enumerate(state):
            terms = max(terms, s[1])
            if s[6]:
                restarts += 1
                if prev is not None:
                    missing = max(missing, prev[i][4] - before.get(i + 1, s[4]))
        prev = state
    return [claims, flags, missing, restarts, terms]


def one(line: str) -> dict:
    """One trace line -> everything the detectors and the analysis need."""
    trace = json.loads(line)
    ticks = trace["ticks"]
    found = [violations(ticks, **how) for how in RULES.values()]
    masks = [sum(1 << RULE_NAMES.index(r) for r in {rule for _, rule, _ in f}) for f in found]
    return dict(
        seed=trace["seed"], kind=trace["kind"], fired=trace["fired"],
        x=featurize(ticks),
        rules=[len(f) for f in found], broken=masks,
        evidence=evidence(ticks) + [trace["fault_tick"]],
        digest=hashlib.sha1(line[line.index('"ticks"') :].encode()).hexdigest(),
    )


def lines(generator, seeds: range, kind: str = ""):
    """Run the Go generator and read its traces from a pipe."""
    cmd = [str(generator), "-start", str(seeds.start), "-n", str(len(seeds)), "-out", "-"]
    if kind:
        cmd += ["-kind", kind]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        with gzip.open(proc.stdout, "rt") as f:
            yield from f
    if proc.returncode:
        raise RuntimeError(f"generator failed with code {proc.returncode}")


def pool(workers: int) -> ProcessPoolExecutor:
    # spawn, not fork: the parent has torch threads running.
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


def chunks(executor, generator, seeds: range, kind: str = "", size: int = 1000):
    """Yield lists of parsed runs, a chunk at a time, so memory stays small.
    Runs whose fault changed nothing are left out: they are healthy runs with a
    faulty label. The number left out is yielded with each chunk."""
    stream = lines(generator, seeds, kind)
    while True:
        part = list(islice(stream, size))
        if not part:
            return
        rows = list(executor.map(one, part, chunksize=8))
        kept = [r for r in rows if r["kind"] == "healthy" or r["fired"]]
        yield kept, len(rows) - len(kept)


def stack(rows) -> np.ndarray:
    return np.stack([r["x"] for r in rows])
