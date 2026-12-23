Runs: 5000 generated, 360 dropped (fault changed nothing), 925 on unused seeds. Train 2231, validation 558, test 926 runs (426 faulty).

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.952 | 0.904 | 0.000 | 1.000 | 1.000 | 1.000 | 0.487 | 1.000 | 0.904 | 0.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| rules_with_sent_log_read_late | 0.960 | 0.920 | 0.000 | 1.000 | 1.000 | 1.000 | 0.575 | 1.000 | 0.920 | 0.000 |
| logreg | 0.935 | 0.847 | 0.066 | 0.916 | 1.000 | 0.920 | 0.312 | 1.000 | 0.366 | 0.000 |
| cnn | 0.961 | 0.898 | 0.037 | 0.954 | 1.000 | 0.992 | 0.475 | 0.997 | 0.834 | 0.003 |

Caught per fault at the strict setting (no false alarms on validation):

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.487 | 1.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 1.000 | 1.000 |
| rules_with_sent_log_read_late | 1.000 | 1.000 | 0.575 | 1.000 |
| logreg | 0.848 | 0.008 | 0.000 | 0.510 |
| cnn | 1.000 | 0.976 | 0.167 | 0.990 |

The learned detectors did not get: len_low, len_high.

Control: the faulty test seeds rerun with no fault. Share still flagged:

- rules: 0.000
- rules_with_sent_messages: 0.000
- rules_with_sent_log_read_late: 0.000
- logreg: 0.077
- cnn: 0.040
