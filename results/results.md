Runs: 6000 generated, 426 dropped (fault changed nothing), 1851 on unused seeds. Train 2231, validation 558, test 934 runs (434 faulty).

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.953 | 0.906 | 0.000 | 1.000 | 1.000 | 1.000 | 0.481 | 1.000 | 0.906 | 0.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| rules_with_sent_log_read_late | 0.962 | 0.924 | 0.000 | 1.000 | 1.000 | 1.000 | 0.582 | 1.000 | 0.924 | 0.000 |
| logreg | 0.922 | 0.813 | 0.078 | 0.901 | 1.000 | 0.888 | 0.152 | 1.000 | 0.387 | 0.002 |
| cnn | 0.945 | 0.883 | 0.049 | 0.940 | 1.000 | 0.991 | 0.371 | 1.000 | 0.858 | 0.005 |

Caught per fault at the strict setting (no false alarms on validation):

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.481 | 1.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 1.000 | 1.000 |
| rules_with_sent_log_read_late | 1.000 | 1.000 | 0.582 | 1.000 |
| logreg | 0.872 | 0.064 | 0.000 | 0.486 |
| cnn | 1.000 | 0.976 | 0.257 | 1.000 |

Control: the faulty test seeds rerun with no fault. Share still flagged:

- rules: 0.000
- rules_with_sent_messages: 0.000
- rules_with_sent_log_read_late: 0.000
- logreg: 0.058
- cnn: 0.053

Faults caught when that kind was left out of training and validation, with the false alarm
rate in brackets. The rules were written knowing all four faults, and so were the model inputs.

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 (0.000) | 1.000 (0.000) | 0.481 (0.000) | 1.000 (0.000) |
| rules_with_sent_messages | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| rules_with_sent_log_read_late | 1.000 (0.000) | 1.000 (0.000) | 0.582 (0.000) | 1.000 (0.000) |
| logreg | 1.000 (0.074) | 0.312 (0.080) | 0.063 (0.096) | 0.886 (0.084) |
| cnn | 1.000 (0.035) | 0.701 (0.051) | 0.042 (0.069) | 0.419 (0.062) |
