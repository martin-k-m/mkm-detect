"""Which seeds are used for what. One seed is one simulated run.

The CALIB, TEST and NEW_FAULT ranges below were written down and committed before
any run in them was generated. Nothing was tuned after scoring them.
"""

from typing import NamedTuple


class Set(NamedTuple):
    seeds: range
    kind: str = ""  # "" is the usual mix: seed % 8 picks healthy or one of four faults


# Fit the models, then pick epochs, settings and the old 5% threshold.
TRAIN = range(0, 2400)
VAL = range(2400, 3000)

REAL = {
    # Probability calibration (Platt) and, from the healthy runs, the strict thresholds.
    "calib": Set(range(20_000, 24_000)),
    "calib_healthy": Set(range(30_000, 50_000), "healthy"),
    # The frozen test sets. Seeds 100000 and up had never been generated.
    "test": Set(range(100_000, 104_000)),
    "test_healthy": Set(range(200_000, 300_000), "healthy"),
    "early_commit": Set(range(300_000, 301_000), "early_commit"),
    "forgot_vote": Set(range(310_000, 311_000), "forgot_vote"),
    # The previous version's test seeds, to see what changes without new runs.
    "old_test": Set(range(5000, 6000)),
}

# A small run of the whole pipeline, for CI. It must never touch a frozen seed.
QUICK_TRAIN = range(0, 240)
QUICK_VAL = range(2400, 2480)
QUICK = {
    "calib": Set(range(50_000, 50_080)),
    "calib_healthy": Set(range(51_000, 51_100), "healthy"),
    "test": Set(range(52_000, 52_160)),
    "test_healthy": Set(range(53_000, 53_100), "healthy"),
    "early_commit": Set(range(54_000, 54_040), "early_commit"),
    "forgot_vote": Set(range(55_000, 55_040), "forgot_vote"),
    "old_test": Set(range(56_000, 56_080)),
}

NEW_FAULTS = ("early_commit", "forgot_vote")
