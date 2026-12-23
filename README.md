# quorum-anomaly

Detects faulty runs of [quorum](https://github.com/martin-k-m/quorum), a Raft key-value store, from event traces made by quorum's own deterministic simulator. A small PyTorch model is compared with two plain baselines.

Built with Claude Code under Martin Muskov's direction.

## Result in one paragraph

**The model does not beat the hand-written rules as a monitor.** With no false alarms allowed, checks of Raft's safety properties catch 94.6% of faulty runs and the CNN catches 87.9%. If 5 false alarms per 100 healthy runs are acceptable, the CNN catches 97.7% with 5.1 false alarms, against 94.6% with none. Its real gain is on lying acknowledgements (97.9% against 80.0%). On a kind of fault left out of training it mostly fails (8% to 50% caught), while the rules are unaffected.

Runs: 4000 generated, 230 dropped (fault changed nothing). Test: 943 runs, 443 faulty.

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.973 | 0.946 | 0.000 | 1.000 | 1.000 | 1.000 | 0.800 | 0.980 | 0.946 | 0.000 |
| logreg | 0.916 | 0.788 | 0.056 | 0.926 | 1.000 | 0.491 | 0.691 | 0.980 | 0.084 | 0.000 |
| cnn | 0.988 | 0.977 | 0.051 | 0.945 | 1.000 | 0.950 | 0.979 | 0.980 | 0.879 | 0.001 |

Control: the faulty test seeds rerun with no fault. Share still flagged:

- rules: 0.000
- logreg: 0.054
- cnn: 0.041

Faults caught when that kind was left out of training:

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.800 | 0.980 |
| logreg | 1.000 | 0.298 | 0.091 | 0.970 |
| cnn | 0.496 | 0.193 | 0.100 | 0.080 |

## What it does

- A Go program drives 5 quorum nodes in the simulator for 400 ticks per seed, with message loss, duplication, delay, partitions and 1 to 3 restarts. That is normal trouble, and Raft is meant to survive it.
- Half the seeds also get one injected fault:

| fault | what happens |
|---|---|
| amnesia | a node restarts with an empty disk |
| lost_tail | a node restarts without its last 1 to 8 log entries |
| false_ack | a follower's replies claim entries it does not have |
| corrupt_entry | entries reach one follower with a changed byte |

- Detectors: **rules** (Raft safety properties, `qa/rules.py`), **logistic regression** on each run's mean, max and min of 22 per-tick numbers, and a **1D CNN** of about 16,000 weights on the full timelines of the same numbers (`qa/model.py`).
- Raft code is not changed. `run.sh` checks out quorum at commit `44be132` and copies in a trace command and one extra simulator method (`AdvanceTapped`), with a test that it behaves like `Advance`.

## Run it

    ./run.sh            # tests, 4000 runs, training, results/ (about 8 minutes on 16 threads)
    ./run.sh quick      # 400 runs, about 15 seconds; too small for the CNN to learn
    ./run.sh test       # Go and Python tests only, on 400 runs; CI runs this on every pull request
    ./run.sh show 3006  # one run: restarts, leaders, rule violations, model verdict

Needs git, Go 1.24+ and [uv](https://docs.astral.sh/uv/). PyTorch is the CPU build. No GPU and no downloaded data.

## Keeping the numbers honest

- Split by seed: 0 to 2399 train, 2400 to 2999 validation, 3000 to 3999 test. Thresholds and the best epoch come from validation only.
- A test checks that a faulty run is identical to the healthy run of the same seed until the fault first acts.
- Control: the faulty test seeds rerun without the fault are flagged no more often than other healthy runs.
- The model's input function takes the trace only, never the label.
- A test checks that no healthy run breaks a rule.
- The CNN row is the mean of 3 training seeds. A second full run on the same machine gave the same numbers.

## Limits

- Simulated faults in a simulated network. Nothing here comes from a real cluster.
- Faulty runs where the fault changed nothing (230 of 2000) are dropped.
- The rules were made stronger after a first look at test results: they had missed restarts and intra-tick log changes because of how the trace is sampled (88.3% then, 94.6% now). The CNN was not changed. The stronger baseline is the one reported.
- Rules and models both see one snapshot per tick plus delivered messages, not sent messages. That is why the rules miss some lying acknowledgements.
