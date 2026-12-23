# quorum-anomaly

Detects faulty runs of [quorum](https://github.com/martin-k-m/quorum), a Raft key-value store, from event traces made by quorum's own deterministic simulator. A small PyTorch model is compared with two plain baselines.

Built with Claude Code under Martin Muskov's direction.

## Result in one paragraph

**The rules win, and they are what I would ship.** Reading replies as they are sent, they catch all 426 faulty test runs with no false alarms. That perfect score is built into the simulator: a reply leaves at the end of a tick and the sender's log is read at that same moment. Read one tick later, they catch 92.0%. With delivered messages only they catch 90.4%. The CNN catches 75.6% with 5 false alarms per 100 healthy runs, and on this version its training is unstable (59% to 85% across three training seeds).

![Share of faulty runs each detector catches, by kind of fault](docs/img/caught-by-fault.svg)

Drawn by `python3 tools/chart.py` from `results/results.json`.

Runs: 5000 generated, 360 dropped (fault changed nothing), 925 on unused seeds. Train 2231, validation 558, test 926 runs (426 faulty).

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.952 | 0.904 | 0.000 | 1.000 | 1.000 | 1.000 | 0.487 | 1.000 | 0.904 | 0.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| rules_with_sent_log_read_late | 0.960 | 0.920 | 0.000 | 1.000 | 1.000 | 1.000 | 0.575 | 1.000 | 0.920 | 0.000 |
| logreg | 0.946 | 0.850 | 0.042 | 0.945 | 1.000 | 0.928 | 0.312 | 1.000 | 0.366 | 0.000 |
| cnn | 0.887 | 0.756 | 0.049 | 0.930 | 1.000 | 0.989 | 0.113 | 0.670 | 0.727 | 0.001 |

"Strict" means the threshold lets no healthy validation run through. Caught per fault at that setting:

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.487 | 1.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 1.000 | 1.000 |
| rules_with_sent_log_read_late | 1.000 | 1.000 | 0.575 | 1.000 |
| logreg | 0.920 | 0.064 | 0.000 | 0.344 |
| cnn | 1.000 | 0.965 | 0.000 | 0.667 |

Faults caught when that kind was left out of training and validation, with the false alarm rate in brackets:

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 (0.000) | 1.000 (0.000) | 0.487 (0.000) | 1.000 (0.000) |
| rules_with_sent_messages | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| rules_with_sent_log_read_late | 1.000 (0.000) | 1.000 (0.000) | 0.575 (0.000) | 1.000 (0.000) |
| logreg | 1.000 (0.040) | 0.472 (0.050) | 0.062 (0.058) | 0.854 (0.046) |
| cnn | 0.459 (0.041) | 0.448 (0.063) | 0.033 (0.036) | 0.028 (0.040) |

The rules rows are the same as above because rules are not trained. They were written knowing all four faults.

## Sent messages: what they add

The question was whether recording replies as they are sent lets a rule catch more lying acknowledgements (false_ack, 80 runs in the test set).

| rules read | caught, of 80 | false alarms |
|---|---|---|
| delivered messages only | 39 | none |
| sent replies too, the log read one tick late | 46 | none |
| sent replies too, the log read as they leave | 80 | none |

**80 of 80 is guaranteed, so it is not a result about detection.** A lie means "I have more than my log holds". The simulator reads that log at the instant the reply leaves, so the comparison cannot miss. A monitor whose reading is one tick late gains 7 runs, not 41. A real system would get close to 80 only if each node logged its log length together with each reply. That is not built here.

To record a lie as sent, the follower now makes it when it sends, not when the reply arrives. This is a different and harder fault than before: the claim has often come true by the time it lands. The delivered-only rules caught 80.6% of the earlier version and catch 48.7% of this one. 154 more runs are dropped, because no lie ever reached a leader. So the numbers here cannot be compared with the ones from before this change.

## What it does

- A Go program drives 5 quorum nodes in the simulator for 400 ticks per seed, with message loss, duplication, delay, partitions and 1 to 3 restarts. A node that is down does nothing and receives nothing. That is normal trouble, and Raft is meant to survive it.
- Half the seeds also get one fault:

| fault | what happens |
|---|---|
| amnesia | at one restart, a node comes back with an empty disk |
| lost_tail | at one restart, a node comes back without its last 1 to 8 log entries |
| false_ack | for 60 to 159 ticks, a follower sends replies claiming entries it does not have. The run counts only once a leader receives one |
| corrupt_entry | for 60 to 159 ticks, some entries reach one follower with a changed byte. The run counts only once a changed entry is committed |

- A monitor records, for each tick: every node's role, term, vote, commit and log length; the term and checksum of newly committed entries; every message as its node sends it; and every message as it is delivered, with the receiver's log length just before it arrived. That last number needs a probe inside the node.
- Detectors: **rules** (Raft safety properties, `qa/rules.py`), **logistic regression** on each run's mean, max and min of 24 per-tick numbers, and a **1D CNN** of about 16,000 weights on the full timelines of the same numbers (`qa/model.py`). Only the rules read the sent messages.
- Raft code is not changed. `run.sh` checks out quorum at commit `44be132` and copies in a trace command and one extra simulator method (`AdvanceTapped`) that can switch a node off and see each message as sent and as delivered. A test checks that it behaves like `Advance` when nothing is down or changed.

## Run it

    ./run.sh            # tests, 5000 runs, training, results/ (about 20 minutes on 6 threads)
    ./run.sh quick      # 400 runs, a smoke run; too small for the CNN to learn
    ./run.sh test       # Go and Python tests only, on 400 runs; CI runs this on every pull request
    ./run.sh show 4046  # one run: here a lying follower that only the sent replies reveal

Needs git, Go 1.24+ and [uv](https://docs.astral.sh/uv/). PyTorch is the CPU build. No GPU and no downloaded data.

## Keeping the numbers honest

- Split by seed: 0 to 2399 train, 2400 to 2999 validation, 4000 to 4999 test. Thresholds and the best epoch come from validation only.
- Seeds 3000 to 3999 are not used. An earlier version tested on them, and the rules were changed after looking.
- The sent-reply rule was written before any result on seeds 4000 to 4999 was seen. The one-tick-late version was added afterwards, to test the perfect score.
- A test checks that healthy train and validation runs break no rule. Test runs are left out of that check, so the rules' false alarms there are measured.
- Tests check that a faulty run is identical to the healthy run of the same seed until the fault first shows, and that a run marked faulty does differ.
- Control: the faulty test seeds rerun without the fault. The rules flag none, logistic regression 5.6%, the CNN 4.6% (their false alarm rates on healthy test runs are 0%, 4.2% and 4.9%). So the detectors are not reacting to the seed or its schedule. This cannot show that the injected faults look like real ones.
- The model's input function takes the trace only, never the label.
- The CNN row is the mean of 3 training seeds. A second full run gave the same numbers.

## What review changed

Fresh reviewers (AI agents reading the code) found real problems. Nodes marked down kept running. A restart fault could hit the wrong restart, or two. Some runs labelled corrupted showed nothing. The rules used a number the model did not get. All are fixed, and the test moved to new seeds.

Before the fixes the CNN caught 87.9% with no false alarms against 94.6% for the rules. After them, and before sent messages were recorded, it caught 96.5% (94.7% to 98.0%) against 95.4%. One simulator bug explains the change: a node marked down kept ticking and starting elections. In a one-off run that undid only that fix, the CNN fell back to 88.0%.

## Limits

- Simulated faults in a simulated network. Nothing here comes from a real cluster.
- Faulty runs where the fault changed nothing (360 of 2500) are dropped.
- The rules and the model inputs were both designed knowing the four faults. "Left out of training" only means the fitted weights did not see it.
- The CNN was not given the sent messages.
- The CNN's training is unstable on this version, and I have not found why. My guess is that some lying runs look healthy in delivered messages while labelled faulty. The saved model that `show` uses is the first training seed, the weakest of the three.
- The log length probe is inside information. Without it the CNN scored 89.8% on this version (84% to 97%), a spread that says more about the training than about the inputs. See `results/without-log-lengths/`. The rules were not tested without it.
- The strict setting hangs on the single highest-scoring healthy validation run, so it is noisy.
- Network size, learning rate and epochs were set by hand, not searched.
