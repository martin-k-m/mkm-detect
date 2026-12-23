# quorum-anomaly

Detects faulty runs of [quorum](https://github.com/martin-k-m/quorum), a Raft key-value store, from event traces made by quorum's own deterministic simulator. A small PyTorch model is compared with two plain baselines.

Built with Claude Code under Martin Muskov's direction.

## Result in one paragraph

**The model is not clearly better than hand-written rules, and the rules are what I would ship.** With no false alarms, checks of Raft's safety properties catch 95.4% of faulty runs and the CNN catches 96.5% on average (94.7% to 98.0% over three training seeds). If 5 false alarms per 100 healthy runs are acceptable, the CNN catches 99.1%, with 4.9. Its real gain is on lying acknowledgements: 89.2% against 80.6% with no false alarms. On a kind of fault left out of training it often fails (6% of lying acknowledgements, 28% of lost log tails), and unlike a rule it cannot say what broke.

![Share of faulty runs each detector catches, by kind of fault](docs/img/caught-by-fault.svg)

Drawn by `python3 tools/chart.py` from `results/results.json`.

Runs: 5000 generated, 206 dropped (fault changed nothing), 957 on unused seeds. Train 2303, validation 580, test 954 runs (454 faulty).

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.977 | 0.954 | 0.000 | 1.000 | 1.000 | 1.000 | 0.806 | 1.000 | 0.954 | 0.000 |
| logreg | 0.964 | 0.921 | 0.052 | 0.941 | 1.000 | 0.936 | 0.741 | 1.000 | 0.220 | 0.000 |
| cnn | 0.996 | 0.991 | 0.049 | 0.948 | 1.000 | 0.992 | 0.972 | 1.000 | 0.965 | 0.000 |

"Strict" means the threshold lets no healthy validation run through. Caught per fault at that setting:

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.806 | 1.000 |
| logreg | 0.624 | 0.104 | 0.019 | 0.073 |
| cnn | 1.000 | 0.981 | 0.892 | 0.983 |

Faults caught when that kind was left out of training and validation, with the false alarm rate in brackets:

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 (0.000) | 1.000 (0.000) | 0.806 (0.000) | 1.000 (0.000) |
| logreg | 1.000 (0.048) | 0.224 (0.070) | 0.102 (0.058) | 0.958 (0.052) |
| cnn | 1.000 (0.039) | 0.277 (0.045) | 0.059 (0.036) | 0.434 (0.053) |

The rules row is the same as above because rules are not trained. They were written knowing all four faults.

## What it does

- A Go program drives 5 quorum nodes in the simulator for 400 ticks per seed, with message loss, duplication, delay, partitions and 1 to 3 restarts. A node that is down does nothing and receives nothing. That is normal trouble, and Raft is meant to survive it.
- Half the seeds also get one fault:

| fault | what happens |
|---|---|
| amnesia | at one restart, a node comes back with an empty disk |
| lost_tail | at one restart, a node comes back without its last 1 to 8 log entries |
| false_ack | for 60 to 159 ticks, a follower's replies claim entries it does not have |
| corrupt_entry | for 60 to 159 ticks, some entries reach one follower with a changed byte. The run counts only once a changed entry is committed |

- A monitor records, for each tick: every node's role, term, vote, commit and log length; the term and checksum of newly committed entries; and every delivered message, with the receiver's log length just before it arrived. That last number needs a probe inside the node. All three detectors get all of this.
- Detectors: **rules** (Raft safety properties, `qa/rules.py`), **logistic regression** on each run's mean, max and min of 24 per-tick numbers, and a **1D CNN** of about 16,000 weights on the full timelines of the same numbers (`qa/model.py`).
- Raft code is not changed. `run.sh` checks out quorum at commit `44be132` and copies in a trace command and one extra simulator method (`AdvanceTapped`), with a test that it behaves like `Advance` when nothing is down or changed.

## Run it

    ./run.sh            # tests, 5000 runs, training, results/ (about 15 minutes on 6 threads)
    ./run.sh quick      # 400 runs, a smoke run; too small for the CNN to learn
    ./run.sh test       # Go and Python tests only, on 400 runs; CI runs this on every pull request
    ./run.sh show 4006  # one run: restarts, leaders, rule violations, model verdict

Needs git, Go 1.24+ and [uv](https://docs.astral.sh/uv/). PyTorch is the CPU build. No GPU and no downloaded data.

## Keeping the numbers honest

- Split by seed: 0 to 2399 train, 2400 to 2999 validation, 4000 to 4999 test. Thresholds and the best epoch come from validation only.
- Seeds 3000 to 3999 are not used. An earlier version tested on them, and the rules were changed after looking.
- The detectors were frozen before seeds 4000 to 4999 were scored. A second run that only added reporting gave the same numbers.
- A test checks that healthy train and validation runs break no rule. Test runs are left out of that check, so the rules' false alarms there are measured.
- Tests check that a faulty run is identical to the healthy run of the same seed until the fault first shows, and that a run marked faulty does differ.
- Control: the faulty test seeds rerun without the fault. Rules flag 0%, logistic regression 5.7%, CNN 5.9% (their false alarm rates on healthy test runs are 0%, 5.2% and 4.9%). So the detectors are not reacting to the seed or its schedule. This cannot show that the injected faults look like real ones.
- The model's input function takes the trace only, never the label.

## What review changed

Fresh reviewers (AI agents reading the code) found real problems. Nodes marked down kept running. A restart fault could hit the wrong restart, or two. Some runs labelled corrupted showed nothing. The rules used a number the model did not get. All are fixed, and the test moved to new seeds. Before the fixes the CNN caught 87.9% with no false alarms against 94.6% for the rules.

**Why the result changed.** One simulator bug explains it: a node marked down kept ticking and starting elections. In a one-off run that undid only that fix, the CNN fell back to 88.0% with no false alarms, close to the old 87.9%, while the rules stayed at 95.4%. The log length inputs are not the reason: without them the CNN catches 97.0%. My guess, not checked, is that a cut-off node that keeps starting elections looks like a fault, so the model needed a higher threshold.

## Limits

- Simulated faults in a simulated network. Nothing here comes from a real cluster.
- Faulty runs where the fault changed nothing (206 of 2500) are dropped.
- The rules and the model inputs were both designed knowing the four faults. "Left out of training" only means the fitted weights did not see it.
- The log length probe is inside information. Without it the CNN did about as well (97.0% with no false alarms) and logistic regression a little worse (90.5% against 92.1% at the 5% setting), see `results/without-log-lengths/`. The rules were not tested without it.
- The strict setting hangs on the single highest-scoring healthy validation run, so it is noisy.
- Network size, learning rate and epochs were set by hand, not searched.
- Only delivered messages are recorded, not sent ones. That is why the rules miss some lying acknowledgements.
