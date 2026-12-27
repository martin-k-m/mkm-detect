# mkm-detect

mkm-detect looks for faulty runs of [mkm-raft](https://github.com/martin-k-m/mkm-raft), a Raft key-value store formerly named quorum, in event traces made by the store's own deterministic simulator. It compares a small PyTorch model with two plain baselines: hand-written rules and logistic regression.

**Everything here is simulated.** The network, the lost and delayed messages, the restarts and all four faults are made by this repo's generator. Nothing comes from a real cluster.

## Measured result

**The rules win, and they are what I would ship.** From delivered messages they catch 90.8% of faulty runs with no false alarms. Reading replies as they are sent, they catch all of them, though that perfect score is built into the simulator. The CNN catches 88.5% with about 5 false alarms per 100 healthy runs (83.1% to 92.4% over six trainings). Before its inputs were scaled, one training in six failed badly and the average was 80.0%.

![Share of faulty runs each detector catches, by kind of fault](docs/img/caught-by-fault.svg)

Drawn by `python3 tools/chart.py` from `results/results.json`.

## Run it

    git clone https://github.com/martin-k-m/mkm-detect && cd mkm-detect
    ./run.sh            # tests, 6000 runs, training, results/ (about 25 minutes on 6 threads)
    ./run.sh quick      # 400 runs, a smoke run; too small for the CNN to learn
    ./run.sh test       # Go and Python tests only, on 400 runs; CI runs this on every pull request
    ./run.sh show 5086  # one run: here a lying follower that only the sent replies reveal

Needs bash, git, Go 1.24+ and [uv](https://docs.astral.sh/uv/). PyTorch is the CPU build. No GPU and no dataset to download: the first run fetches the store's code, and uv fetches the Python packages.

`show` prints the rules' findings on a fresh clone. It also prints a CNN verdict once `./run.sh` has trained a model: the model file is not in the repo.

Claude Code helped build this project, under Martin Muskov's direction.

## The numbers

Runs: 6000 generated, 428 dropped (fault changed nothing), 1850 on unused seeds. Train 2231, validation 558, test 933 runs (433 faulty).

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.954 | 0.908 | 0.000 | 1.000 | 1.000 | 1.000 | 0.487 | 1.000 | 0.908 | 0.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| rules_with_sent_log_read_late | 0.962 | 0.924 | 0.000 | 1.000 | 1.000 | 1.000 | 0.577 | 1.000 | 0.924 | 0.000 |
| logreg | 0.922 | 0.815 | 0.078 | 0.901 | 1.000 | 0.888 | 0.154 | 1.000 | 0.388 | 0.002 |
| cnn | 0.946 | 0.885 | 0.049 | 0.940 | 1.000 | 0.991 | 0.376 | 1.000 | 0.860 | 0.005 |

"Strict" means the threshold lets no healthy validation run through. Caught per fault at that setting:

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.487 | 1.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 1.000 | 1.000 |
| rules_with_sent_log_read_late | 1.000 | 1.000 | 0.577 | 1.000 |
| logreg | 0.872 | 0.064 | 0.000 | 0.486 |
| cnn | 1.000 | 0.976 | 0.261 | 1.000 |

Faults caught when that kind was left out of training and validation, with the false alarm rate in brackets (the CNN row is 3 trainings):

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 (0.000) | 1.000 (0.000) | 0.487 (0.000) | 1.000 (0.000) |
| rules_with_sent_messages | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| rules_with_sent_log_read_late | 1.000 (0.000) | 1.000 (0.000) | 0.577 (0.000) | 1.000 (0.000) |
| logreg | 1.000 (0.074) | 0.312 (0.080) | 0.064 (0.096) | 0.886 (0.084) |
| cnn | 1.000 (0.035) | 0.701 (0.051) | 0.038 (0.069) | 0.419 (0.062) |

The rules rows are the same as above because rules are not trained. They were written knowing all four faults.

## Why some trainings failed, and the fix

In a failed training, 18 of the 32 filters in the network's last layer had stopped responding, and it never learned the corruption flag. In training runs that flag marks every corrupted run and no healthy one, but it is a 1 in very few places. Scaling each input by its mean and spread, taken from the training runs only, fixes it.

The fix was chosen on validation runs, from five settings, before any new test seed was scored (`qa/diagnose.py`, full output in `results/diagnosis.txt`). The rule: every training must learn the corruption flag, then the best average.

| setting, 6 trainings each, on validation | lowest AUC | mean AUC | worst share of corrupted runs caught |
|---|---|---|---|
| as before | 0.815 | 0.918 | 0.062 |
| learning rate 1e-3 | 0.930 | 0.935 | 1.000 |
| 60 epochs | 0.935 | 0.941 | 0.984 |
| inputs scaled (chosen) | 0.918 | 0.946 | 1.000 |
| batch norm | 0.930 | 0.944 | 0.984 |

The last three rows are close. With six trainings each, this does not show that scaling is better than batch norm.

Before and after on the test seeds, six trainings each, at about 5 false alarms per 100 healthy runs:

| | faulty runs caught, mean (worst to best) | corrupted runs caught, worst training | lying runs caught, worst to best |
|---|---|---|---|
| before | 80.0% (58.7 to 85.2) | 1.9% | 5% to 18% |
| after | 88.5% (83.1 to 92.4) | 100% | 6% to 58% |

Lying acknowledgements are still erratic. Only about half of those runs ever show a claim above the log in delivered messages.

## Sent messages: what they add

The question was whether recording replies as they are sent lets a rule catch more lying acknowledgements (false_ack, 78 runs in the test set).

| rules read | caught, of 78 | false alarms |
|---|---|---|
| delivered messages only | 38 | none |
| sent replies too, the log read one tick late | 45 | none |
| sent replies too, the log read as they leave | 78 | none |

**78 of 78 is guaranteed, so it is not a result about detection.** A lie means "I have more than my log holds". The simulator reads that log at the instant the reply leaves, so the comparison cannot miss. A monitor whose reading is one tick late gains 7 runs, not 40. A real system would get close only if each node logged its log length together with each reply. That is not built here.

To record a lie as sent, the follower makes it when it sends, not when the reply arrives. That is a harder fault: the claim has often come true by the time it lands. Numbers for it cannot be compared with those from before sent messages were recorded.

## What it does

- A Go program drives 5 mkm-raft nodes in the simulator for 400 ticks per seed, with message loss, duplication, delay, partitions and 1 to 3 restarts. A node that is down does nothing and receives nothing. That is normal trouble, and Raft is meant to survive it.
- Half the seeds also get one fault:

| fault | what happens |
|---|---|
| amnesia | at one restart, a node comes back with an empty disk |
| lost_tail | at one restart, a node comes back without its last 1 to 8 log entries |
| false_ack | for 60 to 159 ticks, a follower sends replies claiming entries it does not have. The run counts only once a lying reply itself reaches a leader |
| corrupt_entry | for 60 to 159 ticks, some entries reach one follower with a changed byte. The run counts only once a changed entry is committed |

- A monitor records, for each tick: every node's role, term, vote, commit and log length; the term and checksum of newly committed entries; every message as its node sends it; and every message as it is delivered, with the receiver's log length just before it arrived. That last number needs a probe inside the node.
- Detectors: **rules** (Raft safety properties, `qa/rules.py`), **logistic regression** on each run's mean, max and min of 24 per-tick numbers, and a **1D CNN** of about 16,000 weights on the full timelines of the same numbers, scaled (`qa/model.py`). Only the rules read the sent messages.
- Raft code is not changed. `run.sh` checks out mkm-raft at commit `44be132` and copies in a trace command and one extra simulator method (`AdvanceTapped`) that can switch a node off and see each message as sent and as delivered. A test checks that it behaves like `Advance` when nothing is down or changed.

## Keeping the numbers honest

- Split by seed: 0 to 2399 train, 2400 to 2999 validation, 5000 to 5999 test. Thresholds and the best epoch come from validation only.
- Seeds 3000 to 4999 are not used. Earlier versions tested on them, and changes were made after looking.
- The detectors, the fix included, were frozen before seeds 5000 to 5999 were scored.
- A test checks that healthy train and validation runs break no rule. Test runs are left out of that check, so the rules' false alarms there are measured.
- Tests check that a faulty run is identical to the healthy run of the same seed until the fault first shows, and that a run marked faulty does differ.
- Control: the faulty test seeds rerun without the fault. The rules flag none, logistic regression 5.8%, the CNN 5.3% (their false alarm rates on healthy test runs are 0%, 7.8% and 4.9%). So the detectors are not reacting to the seed or its schedule. This cannot show that the injected faults look like real ones.
- The model's input function takes the trace only, never the label.

## The headline, version by version

Caught at the strict setting (no false alarms on validation). Earlier results can be rerun from the commit shown.

| version | commit | test seeds | rules | CNN |
|---|---|---|---|---|
| first | `5da2701` | 3000 to 3999 | 94.6% | 87.9% |
| review fixes | `b7ff084` | 4000 to 4999 | 95.4% | 96.5% |
| sent messages, harder lie | `bffa192` | 4000 to 4999 | 90.4%, or 100% with sent replies | 72.7% |
| inputs scaled | this one | 5000 to 5999 | 90.8%, or 100% with sent replies | 86.0% |

The first version had a simulator bug: a node marked down kept ticking and starting elections. In a one-off run that undid only that fix, the CNN fell from 96.5% back to 88.0%.

A later review found a second labelling bug: a lie lost on the way could still count, through a later honest reply with the same number. It had mislabelled 2 of the 6000 runs, none used for training or validation. It is fixed, and the numbers above are from after the fix.

## Limits

- Simulated faults in a simulated network. Nothing here comes from a real cluster.
- Faulty runs where the fault changed nothing (428 of 3000) are dropped.
- The rules and the model inputs were both designed knowing the four faults. "Left out of training" only means the fitted weights did not see it.
- The CNN was not given the sent messages.
- The model that `show` uses is the first of the six trainings, which was the weakest in the committed results.
- The CNN numbers do not reproduce exactly. A rerun on 26 December 2026 with the same data and package versions, on 3 threads, caught 87.5% (82.9% to 91.5%) instead of 88.5%, and the first training was no longer the weakest. The rules and logistic regression numbers came out the same.
- The log length probe is inside information. Without it the CNN scored about the same (89.4%), see `results/without-log-lengths/`. The rules were not tested without it.
- The strict setting hangs on the single highest-scoring healthy validation run, so it is noisy.
- Network size, learning rate and epochs were set by hand, not searched.
