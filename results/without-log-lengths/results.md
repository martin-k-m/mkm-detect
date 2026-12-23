Runs: 6000 generated, 426 dropped (fault changed nothing), 1851 on unused seeds. Train 2231, validation 558, test 934 runs (434 faulty).

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.953 | 0.906 | 0.000 | 1.000 | 1.000 | 1.000 | 0.481 | 1.000 | 0.906 | 0.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| rules_with_sent_log_read_late | 0.962 | 0.924 | 0.000 | 1.000 | 1.000 | 1.000 | 0.582 | 1.000 | 0.924 | 0.000 |
| logreg | 0.909 | 0.820 | 0.102 | 0.875 | 1.000 | 0.896 | 0.177 | 1.000 | 0.382 | 0.006 |
| cnn | 0.950 | 0.892 | 0.046 | 0.944 | 1.000 | 0.996 | 0.414 | 1.000 | 0.853 | 0.004 |

Caught per fault at the strict setting (no false alarms on validation):

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.481 | 1.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 1.000 | 1.000 |
| rules_with_sent_log_read_late | 1.000 | 1.000 | 0.582 | 1.000 |
| logreg | 0.792 | 0.016 | 0.000 | 0.619 |
| cnn | 1.000 | 0.967 | 0.245 | 1.000 |

The learned detectors did not get: len_low, len_high.

Control: the faulty test seeds rerun with no fault. Share still flagged:

- rules: 0.000
- rules_with_sent_messages: 0.000
- rules_with_sent_log_read_late: 0.000
- logreg: 0.090
- cnn: 0.047
