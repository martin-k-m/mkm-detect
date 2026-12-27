import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from qa.data import APP_RESP, FEATURES, featurize, read_traces, split_of
from qa.metrics import auc, report, threshold_for
from qa.model import Net, train_cnn
from qa.rules import violations
from qa.show import main as show


def node(role=0, term=1, vote=1, commit=0, last=0, up=1, restarted=0):
    return [role, term, vote, commit, last, up, restarted]


def tick(changes=None, c=(), m=(), s=()):
    state = [node() for _ in range(5)]
    for i, kw in (changes or {}).items():
        state[i] = node(**kw)
    return {"n": state, "c": list(c), "m": list(m), "s": list(s)}


def broken(*ticks):
    return {rule for _, rule, _ in violations(list(ticks))}


def test_quiet_trace_breaks_nothing():
    assert broken(tick(), tick()) == set()


@pytest.mark.parametrize(
    "rule,ticks",
    [
        ("two_leaders_in_one_term", [tick({0: dict(role=2)}), tick({1: dict(role=2)})]),
        ("term_went_back", [tick({0: dict(term=3)}), tick({0: dict(term=1)})]),
        ("vote_changed_in_term", [tick({0: dict(vote=2)}), tick({0: dict(vote=3)})]),
        ("commit_went_back", [tick({0: dict(commit=4, last=4)}), tick({0: dict(commit=2, last=4)})]),
        ("log_shorter_after_restart", [tick({0: dict(last=4)}), tick({0: dict(last=2, restarted=1)})]),
        ("leader_log_shrank", [tick({0: dict(role=2, last=4)}), tick({0: dict(role=2, last=2)})]),
        ("committed_entries_disagree", [tick(c=[[1, 1, 1, 7]]), tick(c=[[2, 1, 1, 8]])]),
        ("acked_entries_it_never_had", [tick(m=[[APP_RESP, 2, 1, 1, 0, 0, 0, 9, 0, 0, 0]])]),
        ("leader_missing_committed_entries", [tick(c=[[1, 3, 1, 7]]), tick({1: dict(role=2, term=2)})]),
    ],
)
def test_each_rule_fires(rule, ticks):
    assert rule in broken(*ticks)


def test_new_leader_one_entry_short_is_seen_despite_its_empty_entry():
    log = tick(c=[[1, 3, 1, 7]])
    assert "leader_missing_committed_entries" in broken(log, tick({1: dict(role=2, term=2, last=3)}))
    assert "leader_missing_committed_entries" not in broken(log, tick({1: dict(role=2, term=2, last=4)}))


def test_commit_needs_a_majority():
    two = {0: dict(last=3, commit=3), 1: dict(last=3)}
    assert "committed_without_a_majority" in broken(tick(two))
    assert "committed_without_a_majority" not in broken(tick(two | {2: dict(last=3)}))


def test_sent_replies_catch_a_lie_that_the_log_later_covers():
    ack = [APP_RESP, 2, 1, 1, 0, 0, 0, 5, 0, 0]
    ticks = [tick({1: dict(last=3)}, s=[ack]), tick({1: dict(last=5)}, m=[ack + [0]])]
    assert violations(ticks) == []
    assert (0, "sent_ack_beyond_log", 2) in violations(ticks, sent=True)
    # read the log one tick late and the lie has come true
    assert violations(ticks, sent=True, late=1) == []


def test_a_late_check_is_not_made_after_the_run_ends():
    ack = [APP_RESP, 2, 1, 1, 0, 0, 0, 5, 0, 0]
    assert violations([tick({1: dict(last=3)}, s=[ack])], sent=True, late=1) == []


def test_a_leader_need_not_hold_what_a_later_term_committed():
    # term 6 committed index 3; a delayed election then makes node 2 leader of term 5
    later = {0: dict(role=2, term=6, commit=3, last=3)}
    ticks = [tick(later, c=[[1, 3, 6, 7]]), tick(later | {1: dict(role=2, term=5, last=1)})]
    assert "leader_missing_committed_entries" not in broken(*ticks)


def test_honest_sent_reply_is_not_a_lie():
    ack = [APP_RESP, 2, 1, 1, 0, 0, 0, 5, 0, 0]
    assert violations([tick({1: dict(last=5)}, s=[ack])], sent=True) == []
    # it got the entries, replied, then moved to a later term within one tick
    later = tick({1: dict(term=2, last=5)}, s=[ack])
    assert violations([tick({1: dict(last=3)}), later], sent=True) == []


def test_rejected_ack_is_not_a_lie():
    assert broken(tick(m=[[APP_RESP, 2, 1, 1, 0, 0, 0, 9, 1, 0, 0]])) == set()


def test_log_cut_back_within_a_tick_is_not_a_lie():
    # node 2 held 9 entries when a later message arrived, then lost the tail
    seen = [3, 1, 2, 1, 0, 0, 0, 0, 0, 0, 9]
    ack = [APP_RESP, 2, 1, 1, 0, 0, 0, 9, 0, 0, 0]
    assert broken(tick(m=[seen, ack])) == set()


def test_ack_is_bounded_by_the_log_of_that_term():
    # node 2 had 9 entries in term 1, then 3 in term 2, and claims 6 in term 2
    before = tick({1: dict(last=9)})
    after = tick({1: dict(term=2, last=3)}, m=[[APP_RESP, 2, 1, 2, 0, 0, 0, 6, 0, 0, 0]])
    after2 = tick({1: dict(term=2, last=3)}, m=after["m"])
    assert "acked_entries_it_never_had" in broken(before, after, after2)


def test_lost_tail_is_seen_even_if_entries_arrive_the_same_tick():
    refill = [3, 1, 2, 1, 0, 0, 0, 0, 0, 0, 2]  # it had 2 entries when the next message came
    assert "log_shorter_after_restart" in broken(
        tick({1: dict(last=4)}), tick({1: dict(last=4, restarted=1)}, m=[refill]))


def test_features_shape_and_checksum_flag():
    x = featurize([tick(c=[[1, 1, 1, 7]]), tick(c=[[2, 1, 1, 8]])])
    assert x.shape == (5, len(FEATURES), 2)
    flag = FEATURES.index("checksum_mismatch")
    assert x[1, flag, 1] == 1 and x[:, flag].sum() == 1


def test_receiver_log_length_features():
    shrunk = [3, 1, 2, 1, 0, 0, 0, 0, 0, 0, 1]  # node 2 held 1 entry when this arrived
    grown = [3, 1, 2, 1, 0, 0, 0, 0, 0, 0, 9]
    x = featurize([tick({1: dict(last=4)}), tick({1: dict(last=4)}, m=[shrunk, grown])])
    low, high = FEATURES.index("len_low"), FEATURES.index("len_high")
    assert x[1, low, 1] < 0 < x[1, high, 1]
    assert x[0, low, 1] == 0 and x[0, high, 1] == 0


def test_splits_are_disjoint_ordered_and_sized():
    names = [split_of(s, 6000) for s in range(6000)]
    order = ("train", "val", "unused", "test")
    assert [names.count(n) for n in order] == [2400, 600, 2000, 1000]
    assert names == sorted(names, key=order.index)


def test_inputs_are_scaled_from_the_training_runs_only():
    x, y = torch.rand(8, 5, len(FEATURES), 20), np.array([0, 1] * 4)
    x[:, :, 0] *= 0.01  # a tiny input
    unlike = x + 5  # validation runs that look nothing like the training runs
    net = train_cnn(x, y, unlike, y, epochs=1, log=lambda _: None)
    assert torch.allclose(net.mean, x.mean(dim=(0, 1, 3), keepdim=True))
    assert net.std[0, 0, 0, 0] < net.std[0, 0, 1, 0]
    plain = train_cnn(x, y, unlike, y, epochs=1, log=lambda _: None, standardise=False)
    assert float(plain.mean.abs().sum()) == 0 and float(plain.std.min()) == 1


def test_model_ignores_node_order():
    torch.manual_seed(0)
    net = Net(len(FEATURES))
    x = torch.rand(2, 5, len(FEATURES), 40)
    assert torch.allclose(net(x), net(x[:, [4, 2, 0, 1, 3]]), atol=1e-5)


def test_metrics():
    y = np.array([0, 0, 0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.95])
    assert auc(y, score) == pytest.approx(7 / 8)
    cut = threshold_for(y, score, 0.25)
    assert (score[y == 0] >= cut).mean() <= 0.25
    kinds = np.array(["healthy"] * 4 + ["amnesia"] * 2)
    got = report(y, score >= cut, kinds)
    assert got["recall"] == 1 and got["false_alarm_rate"] == 0.25 and got["precision"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "kind,fired,fault_tick,says",
    [
        ("healthy", False, -1, "injected = nothing (a healthy run)"),
        ("lost_tail", False, -1, "injected = lost_tail, which changed nothing in this run"),
        ("false_ack", True, 7, "injected = false_ack, first effect at tick 7"),
    ],
)
def test_show_says_what_happened_and_why_there_is_no_cnn_verdict(
        tmp_path, monkeypatch, capsys, kind, fired, fault_tick, says):
    trace = dict(seed=1, kind=kind, fired=fired, fault_tick=fault_tick, ticks=[tick()])
    with gzip.open(tmp_path / "one.jsonl.gz", "wt") as f:
        f.write(json.dumps(trace) + "\n")
    model = str(tmp_path / "cnn.pt")  # not there, as in a fresh clone
    monkeypatch.setattr("sys.argv", ["show", str(tmp_path / "one.jsonl.gz"), "--model", model])
    show()
    out = capsys.readouterr().out
    assert says in out
    assert f"cnn: no verdict, there is no model at {model}" in out


def test_the_chart_states_the_false_alarm_rates_it_was_drawn_with():
    root = Path(__file__).resolve().parent.parent
    rates = json.loads((root / "results/results.json").read_text())["detectors"]
    svg = (root / "docs/img/caught-by-fault.svg").read_text(encoding="utf-8")
    assert f"CNN {rates['cnn']['false_alarm_rate'] * 100:.1f}" in svg
    assert f"logistic regression {rates['logreg']['false_alarm_rate'] * 100:.1f}" in svg


@pytest.mark.skipif("TRACES" not in os.environ, reason="run through run.sh to check real traces")
def test_real_healthy_runs_break_no_rule_and_traces_are_unique():
    """Only train and validation seeds: the rules' false alarms on test are measured."""
    with gzip.open(os.environ["TRACES"], "rt") as f:
        total = sum(1 for _ in f)
    seen, healthy = set(), 0
    for trace in read_traces(os.environ["TRACES"]):
        key = hash(str(trace["ticks"]))
        assert key not in seen, "two seeds gave the same trace"
        seen.add(key)
        if trace["kind"] == "healthy" and split_of(trace["seed"], total) in ("train", "val"):
            healthy += 1
            assert violations(trace["ticks"], sent=True) == [], trace["seed"]
    assert healthy > 0
