Runs: 5000 generated, 206 dropped (fault changed nothing), 957 on unused seeds. Train 2303, validation 580, test 954 runs (454 faulty).

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.977 | 0.954 | 0.000 | 1.000 | 1.000 | 1.000 | 0.806 | 1.000 | 0.954 | 0.000 |
| logreg | 0.955 | 0.905 | 0.060 | 0.932 | 1.000 | 0.904 | 0.713 | 1.000 | 0.086 | 0.000 |
| cnn | 0.997 | 0.993 | 0.063 | 0.935 | 1.000 | 0.992 | 0.981 | 1.000 | 0.970 | 0.001 |

Caught per fault at the strict setting (no false alarms on validation):

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.806 | 1.000 |
| logreg | 0.272 | 0.008 | 0.009 | 0.031 |
| cnn | 1.000 | 0.984 | 0.895 | 0.997 |

The learned detectors did not get: len_low, len_high.

Control: the faulty test seeds rerun with no fault. Share still flagged:

- rules: 0.000
- logreg: 0.051
- cnn: 0.067
