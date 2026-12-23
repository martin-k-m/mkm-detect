Runs: 6000 generated, 428 dropped (fault changed nothing), 1850 on unused seeds. Train 2231, validation 558, test 933 runs (433 faulty).

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.954 | 0.908 | 0.000 | 1.000 | 1.000 | 1.000 | 0.487 | 1.000 | 0.908 | 0.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| rules_with_sent_log_read_late | 0.962 | 0.924 | 0.000 | 1.000 | 1.000 | 1.000 | 0.577 | 1.000 | 0.924 | 0.000 |
| logreg | 0.910 | 0.822 | 0.102 | 0.875 | 1.000 | 0.896 | 0.179 | 1.000 | 0.383 | 0.006 |
| cnn | 0.951 | 0.894 | 0.046 | 0.944 | 1.000 | 0.996 | 0.419 | 1.000 | 0.855 | 0.004 |

Caught per fault at the strict setting (no false alarms on validation):

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.487 | 1.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 1.000 | 1.000 |
| rules_with_sent_log_read_late | 1.000 | 1.000 | 0.577 | 1.000 |
| logreg | 0.792 | 0.016 | 0.000 | 0.619 |
| cnn | 1.000 | 0.967 | 0.248 | 1.000 |

The learned detectors did not get: len_low, len_high.

Control: the faulty test seeds rerun with no fault. Share still flagged:

- rules: 0.000
- rules_with_sent_messages: 0.000
- rules_with_sent_log_read_late: 0.000
- logreg: 0.090
- cnn: 0.047
