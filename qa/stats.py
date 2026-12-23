"""Confidence intervals, precision at low fault rates, and probability calibration.

A "flags" array has one row per training seed and one column per run. Rules have
one row. Intervals are 95%. They cover which runs were drawn and, for trained
models, which training seed: both are resampled together.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import beta

REPS = 2000


def exact_interval(hits: int, n: int) -> tuple[float, float]:
    """Clopper-Pearson interval. Unlike the bootstrap it is not [0, 0] when
    nothing was seen: 0 of 1000 still allows a rate of up to 0.0037."""
    low = beta.ppf(0.025, hits, n - hits + 1) if hits else 0.0
    high = beta.ppf(0.975, hits + 1, n - hits) if hits < n else 1.0
    return float(low), float(high)


def seed_weights(seeds: int, rng) -> np.ndarray:
    """[REPS, seeds]: how much each training seed counts in each resample."""
    return rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=REPS) / seeds


def resample_rate(flags: np.ndarray, weights: np.ndarray, rng) -> np.ndarray:
    """One flagged share per resample. Runs with the same flags across seeds are
    grouped, so 100000 runs cost no more than a few hundred."""
    patterns, counts = np.unique(flags.T, axis=0, return_counts=True)
    n = flags.shape[1]
    draws = rng.multinomial(n, counts / n, size=REPS)  # [REPS, patterns]
    return (draws * (weights @ patterns.T)).sum(axis=1) / n


def rate(flags: np.ndarray, seed: int = 0) -> list[float]:
    """[share flagged, low, high], the mean over training seeds."""
    flags = np.atleast_2d(flags).astype(float)
    value = float(flags.mean())
    if value in (0.0, 1.0):  # the bootstrap would give an interval of no width
        n = flags.shape[1]
        return [value, *exact_interval(int(value * n), n)]
    rng = np.random.default_rng(seed)
    draws = resample_rate(flags, seed_weights(len(flags), rng), rng)
    return [value, *np.quantile(draws, [0.025, 0.975]).tolist()]


def precision_at(recall, false_alarms, prevalence):
    """Share of alarms that are real, if `prevalence` of all runs are faulty."""
    real = prevalence * np.asarray(recall, float)
    false = (1 - prevalence) * np.asarray(false_alarms, float)
    with np.errstate(invalid="ignore"):
        return real / (real + false)


def precision(faulty: np.ndarray, healthy: np.ndarray, prevalence: float, seed: int = 0) -> list:
    """[precision, low, high] at this fault rate. With no false alarm seen, the
    low end comes from the exact upper bound on the false alarm rate."""
    faulty, healthy = np.atleast_2d(faulty).astype(float), np.atleast_2d(healthy).astype(float)
    recall, alarms = faulty.mean(), healthy.mean()
    if recall == 0 and alarms == 0:
        return [None, None, None]  # it never raises an alarm
    value = float(precision_at(recall, alarms, prevalence))
    rng = np.random.default_rng(seed)
    if alarms == 0:
        worst = exact_interval(0, healthy.shape[1])[1]
        low_recall = rate(faulty, seed)[1]
        return [value, float(precision_at(low_recall, worst, prevalence)), 1.0]
    weights = seed_weights(len(faulty), rng)  # the same seeds for both rates
    draws = precision_at(resample_rate(faulty, weights, rng), resample_rate(healthy, weights, rng), prevalence)
    return [value, *np.nanquantile(draws, [0.025, 0.975]).tolist()]


def auc_interval(y: np.ndarray, score: np.ndarray, seed: int = 0) -> list[float]:
    """[AUC, low, high] with faulty and healthy runs resampled separately."""
    score = np.atleast_2d(score)
    seeds, n = score.shape
    ranked = [np.unique(s, return_inverse=True)[1] for s in score]

    def auc_of(rank, w):
        pos, neg = np.bincount(rank, w * (y == 1)), np.bincount(rank, w * (y == 0))
        below = np.cumsum(neg) - neg
        return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))

    value = float(np.mean([auc_of(r, np.ones(n)) for r in ranked]))
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in (0, 1)]
    draws = np.empty(REPS)
    for i in range(REPS):
        w = np.zeros(n)
        for g in groups:
            w[g] = rng.multinomial(len(g), np.full(len(g), 1 / len(g)))
        draws[i] = np.mean([auc_of(ranked[k], w) for k in rng.integers(0, seeds, seeds)])
    return [value, *np.quantile(draws, [0.025, 0.975]).tolist()]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def logit(p):
    return np.log(p / (1 - p))


def platt(y: np.ndarray, score: np.ndarray):
    """Fit P(faulty) = sigmoid(a * score + b) on the calibration runs, by the
    usual likelihood: the a and b that make the labels most probable."""
    y = y.astype(float)

    def loss(w):
        z = w[0] * score + w[1]
        gap = sigmoid(z) - y
        return np.mean(np.logaddexp(0, z) - y * z), np.array([np.mean(gap * score), np.mean(gap)])

    a, b = minimize(loss, [1.0, 0.0], jac=True, method="BFGS").x
    return float(a), float(b)


def shift_prior(score, a, b, fitted_rate, prevalence):
    """The calibrated probability if `prevalence` of runs are faulty rather than
    the `fitted_rate` seen while calibrating (Bayes' rule on the odds)."""
    return sigmoid(a * score + b - logit(fitted_rate) + logit(prevalence))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: the gap between the stated probability and
    the share that really is faulty, averaged over ten equal-width bins."""
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[which == b].mean() - p[which == b].mean()) * (which == b).mean()
                     for b in range(bins) if (which == b).any()))


BINS = (0, 0.001, 0.01, 0.1, 0.5, 0.9, 1.0000001)


def bins_at(p_faulty: np.ndarray, p_healthy: np.ndarray, prevalence: float) -> np.ndarray:
    """For each probability bin: [weight of all runs, weight of faulty runs, sum
    of stated probability], with faulty runs counted as `prevalence` of all."""
    p = np.concatenate([p_faulty, p_healthy])
    w = np.concatenate([np.full(len(p_faulty), prevalence / len(p_faulty)),
                        np.full(len(p_healthy), (1 - prevalence) / len(p_healthy))])
    faulty = np.arange(len(p)) < len(p_faulty)
    which = np.searchsorted(BINS, p, "right") - 1
    k = len(BINS) - 1
    return np.stack([np.bincount(which, w, k), np.bincount(which, w * faulty, k),
                     np.bincount(which, w * p, k)], axis=1)
