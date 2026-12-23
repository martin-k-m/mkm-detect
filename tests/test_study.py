"""Checks on the parts that turn scores into claims: intervals, precision at low
fault rates, calibration, seed sets and which runs thresholds may come from."""

import pathlib
import re

import numpy as np
import pytest

from qa import seeds, stats
from qa.metrics import auc
from qa.report import Scores
from qa.runs import RULE_NAMES, evidence
from qa.train import without

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_nothing_seen_still_allows_a_rate_above_zero():
    low, high = stats.exact_interval(0, 1000)
    assert low == 0 and high == pytest.approx(0.00368, abs=1e-5)
    value, low, high = stats.rate(np.zeros((3, 1000)))
    assert value == 0 and high == pytest.approx(0.00368, abs=1e-5)
    value, low, high = stats.rate(np.ones((1, 50)))
    assert value == 1 and 0.9 < low < 1 and high == 1


def test_interval_narrows_with_more_runs():
    rng = np.random.default_rng(1)
    few, many = (rng.random((1, n)) < 0.3 for n in (100, 10000))
    for flags in (few, many):
        value, low, high = stats.rate(flags)
        assert low < value < high
    assert np.diff(stats.rate(many)[1:]) < np.diff(stats.rate(few)[1:]) / 5


def test_interval_includes_the_spread_between_training_seeds():
    one = np.zeros((1, 2000), bool)
    one[:, ::2] = True
    # two seeds that flag 20% and 80% of runs: the same mean, much less certain
    two = np.stack([np.arange(2000) % 5 == 0, np.arange(2000) % 5 != 0])
    assert stats.rate(one)[0] == stats.rate(two)[0] == 0.5
    assert np.diff(stats.rate(two)[1:]) > 5 * np.diff(stats.rate(one)[1:])


def test_precision_when_faults_are_rare():
    assert stats.precision_at(0.9, 0.05, 0.001) == pytest.approx(0.0177, abs=1e-4)
    assert stats.precision_at(0.9, 0.05, 0.5) == pytest.approx(0.9 / 0.95)


def test_no_false_alarm_seen_does_not_mean_certain_precision():
    caught = np.ones((1, 500), bool)
    value, low, high = stats.precision(caught, np.zeros((1, 1000), bool), 0.001)
    assert value == 1 and high == 1 and low < 0.3
    assert stats.precision(caught, np.zeros((1, 100000), bool), 0.001)[1] > 0.95


def test_auc_interval_agrees_with_auc():
    rng = np.random.default_rng(2)
    y = (rng.random(400) < 0.5).astype(int)
    score = np.round(rng.normal(y, 1.0), 1)  # rounded, so there are ties
    value, low, high = stats.auc_interval(y, score[None])
    assert value == pytest.approx(auc(y, score)) and low < value < high


def test_prior_shift():
    score = np.array([-2.0, 0.0, 3.0])
    same = stats.shift_prior(score, 1.5, -0.2, 0.4, 0.4)
    assert same == pytest.approx(stats.sigmoid(1.5 * score - 0.2))
    rare = stats.shift_prior(score, 1.5, -0.2, 0.4, 0.001)
    assert (rare < same).all()
    # even odds at a balanced mix becomes the base rate itself
    assert stats.shift_prior(np.array([0.0]), 1.0, 0.0, 0.5, 0.001) == pytest.approx(0.001)


def test_platt_recovers_a_known_scale():
    rng = np.random.default_rng(3)
    score = rng.normal(0, 3, 20000)
    y = rng.random(20000) < stats.sigmoid(0.5 * score - 1)
    a, b = stats.platt(y, score)
    assert a == pytest.approx(0.5, abs=0.03) and b == pytest.approx(-1, abs=0.06)
    assert stats.ece(y, stats.sigmoid(a * score + b)) < stats.ece(y, stats.sigmoid(score)) / 3


def test_bins_weigh_faulty_runs_as_the_prevalence():
    bins = stats.bins_at(np.array([0.95, 0.0005]), np.array([0.0005] * 8), 0.001)
    assert bins[:, 0].sum() == pytest.approx(1) and bins[:, 1].sum() == pytest.approx(0.001)
    assert bins[-1, 1] == pytest.approx(0.0005)


@pytest.mark.parametrize("sets", [seeds.REAL, seeds.QUICK], ids=["real", "quick"])
def test_no_seed_is_used_twice(sets):
    train, val = (seeds.TRAIN, seeds.VAL) if sets is seeds.REAL else (seeds.QUICK_TRAIN, seeds.QUICK_VAL)
    ranges = sorted([train, val, *[s.seeds for s in sets.values()]], key=lambda r: r.start)
    for a, b in zip(ranges, ranges[1:]):
        assert a.stop <= b.start, (a, b)


def test_the_quick_run_never_touches_a_frozen_seed():
    frozen = [s.seeds for name, s in seeds.REAL.items() if name != "old_test"]
    used = [seeds.QUICK_TRAIN, seeds.QUICK_VAL, *[s.seeds for s in seeds.QUICK.values()]]
    for q in used:
        for f in frozen:
            assert q.stop <= f.start or f.stop <= q.start, (q, f)


def test_thresholds_never_come_from_test_runs():
    rng = np.random.default_rng(4)
    z = {"calib_healthy/cnn": rng.random((2, 5000)), "val/cnn": rng.random((2, 100)),
         "val/kind": np.array(["healthy", "amnesia"] * 50),
         "test/cnn": rng.random((2, 100)) + 100, "test_healthy/cnn": rng.random((2, 100)) + 100}
    sc = Scores(z)
    for point in ("val5", "strict", "low"):
        assert (sc.thresholds("cnn", point) < 2).all(), point
    assert (z["calib_healthy/cnn"] >= sc.thresholds("cnn", "low")[:, None]).mean() <= 0.001


def test_leaving_a_fault_out_removes_every_run_of_it():
    kinds = np.array(["healthy", "amnesia", "false_ack", "amnesia"])
    part = dict(kind=kinds, x=np.arange(4), s=np.arange(4), y=(kinds != "healthy").astype(int))
    assert without(part, "amnesia")["x"].tolist() == [0, 2]


def test_a_left_out_model_is_judged_at_its_own_threshold():
    kinds = np.array(["healthy"] * 50 + ["amnesia"] * 50)
    full = np.concatenate([np.full(50, 5.0), np.full(50, 6.0)])[None]
    z = {"val/kind": kinds, "val/cnn": full, "val/cnn-without-amnesia": full - 5,
         "test/cnn": full, "test/cnn-without-amnesia": full - 5}
    assert Scores(z).flags("test", "cnn", "val5", fault="amnesia")[0, 50:].all()


def test_every_rule_has_a_name_in_the_list():
    source = (ROOT / "qa/rules.py").read_text()
    assert set(re.findall(r'found\.append\(\(t, "(\w+)"', source)) == set(RULE_NAMES)


def test_evidence_counts_what_a_monitor_saw():
    def node(commit=0, last=0, restarted=0, term=1):
        return [0, term, 0, commit, last, 1, restarted]

    ack = [5, 2, 1, 1, 0, 0, 0, 9, 0, 0, 4]  # node 2 claims 9 entries
    ticks = [
        {"n": [node(), node(last=6), node(), node(), node()], "c": [[1, 1, 1, 7]], "m": [], "s": []},
        {"n": [node(), node(last=4, restarted=1, term=3), node(), node(), node()],
         "c": [[2, 1, 1, 8]], "m": [ack], "s": []},
    ]
    claims, flags, missing, restarts, terms = evidence(ticks)
    assert (claims, flags, missing, restarts, terms) == (1, 1, 2, 1, 3)
