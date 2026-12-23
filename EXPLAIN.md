# How it works

## The question

A Raft cluster has a bug or a broken disk. Can a program tell, from a record of what the nodes did, that a run went wrong? And is a learned model better at it than rules written from the Raft paper?

## One run

A Go program drives 5 nodes of [mkm-raft](https://github.com/martin-k-m/mkm-raft) in a simulator for 400 ticks. One number, the seed, decides everything: which messages are lost, when the network splits, which node restarts. So a run can be repeated exactly.

Half the seeds also get one fault. Two more fault kinds, early_commit and forgot_vote, can be asked for by name. They were added after the detectors were built, and no model trains on them. A test hashes the first 64 seeds to show that adding them changed no older trace.

A run whose fault changed nothing is thrown away. It is a healthy run with a faulty label.

## The detectors

- **Rules.** Raft promises things: one leader per term, no vote changed within a term, a log that does not shrink after a restart, and so on. `qa/rules.py` checks each one. Any broken promise is an alarm.
- **Logistic regression and boosted trees.** Each run is boiled down to the mean, largest and smallest value of 24 numbers per tick: 72 numbers. Logistic regression draws one straight boundary. Boosted trees add up many small decision trees, each fixing what the earlier ones got wrong.
- **CNN.** Slides small filters along each node's timeline, then keeps the strongest and the average response over all nodes and ticks. So it does not matter which node is faulty, or when.

## Which runs do what

| seeds | used for |
|---|---|
| training | fitting the models |
| validation | picking the epoch, the settings and the 5% threshold |
| calibration | turning scores into probabilities, and the strict threshold |
| test | scored once, only reported |

The ranges are in `qa/seeds.py`. They were committed before any calibration or test run was generated. The git history shows the order.

## Why precision at 1 in 1000 matters

Say one run in 1000 is faulty. A detector catches 90% of them and raises a false alarm on 5% of healthy runs. In 100000 runs that is 90 real alarms and 4995 false ones: fewer than 2 alarms in 100 are real. Balanced accuracy hides this, because it pretends half the runs are faulty.

So two things matter: the false alarm rate has to be tiny, and it has to be measured with enough healthy runs to know that it is tiny. That is why there are 100000 healthy test runs.

## Intervals

A number from a sample would be a bit different with another sample. To see how different, resample the test runs with replacement 2000 times and take the middle 95% of the results. For trained models the training seed is resampled too, because two trainings of one network can differ a lot.

When nothing was seen (no false alarm at all) resampling gives the interval "0 to 0", which is wrong. 0 out of 100000 still allows a rate of about 0.004%. The exact binomial interval (Clopper-Pearson) says so, and it is used in that case.

## Calibration

A score is not a probability. Platt scaling fits two numbers on the calibration runs so that "0.8" means faulty about 8 times in 10. Those runs are about half faulty. To move to 1 in 1000, the odds are multiplied by the change in base rate (Bayes' rule). Then the result is checked on the test runs, with healthy runs weighted to be 999 in 1000.

## The code

| file | what it does |
|---|---|
| `gen/` | the Go trace generator and its tests |
| `qa/seeds.py` | which seeds are used for what |
| `qa/data.py` | a trace to numbers |
| `qa/rules.py` | the Raft properties |
| `qa/model.py` | logistic regression, trees, CNN |
| `qa/runs.py` | streams runs from the generator, so no large file is written |
| `qa/train.py` | trains, then scores every set |
| `qa/stats.py` | intervals, precision, calibration |
| `qa/report.py` | scores to `results/` |
| `tools/plant_bugs.py` | breaks the code on purpose and checks that a test notices |

Built with Claude Code under Martin Muskov's direction.
