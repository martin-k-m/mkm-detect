Runs: 5000 generated, 360 dropped (fault changed nothing), 925 on unused seeds. Train 2231, validation 558, test 926 runs (426 faulty).

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.952 | 0.904 | 0.000 | 1.000 | 1.000 | 1.000 | 0.487 | 1.000 | 0.904 | 0.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| rules_with_sent_log_read_late | 0.960 | 0.920 | 0.000 | 1.000 | 1.000 | 1.000 | 0.575 | 1.000 | 0.920 | 0.000 |
| logreg | 0.946 | 0.850 | 0.042 | 0.945 | 1.000 | 0.928 | 0.312 | 1.000 | 0.366 | 0.000 |
| cnn | 0.887 | 0.756 | 0.049 | 0.930 | 1.000 | 0.989 | 0.113 | 0.670 | 0.727 | 0.001 |

Caught per fault at the strict setting (no false alarms on validation):

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.487 | 1.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 1.000 | 1.000 |
| rules_with_sent_log_read_late | 1.000 | 1.000 | 0.575 | 1.000 |
| logreg | 0.920 | 0.064 | 0.000 | 0.344 |
| cnn | 1.000 | 0.965 | 0.000 | 0.667 |

Control: the faulty test seeds rerun with no fault. Share still flagged:

- rules: 0.000
- rules_with_sent_messages: 0.000
- rules_with_sent_log_read_late: 0.000
- logreg: 0.056
- cnn: 0.046

Faults caught when that kind was left out of training and validation, with the false alarm
rate in brackets. The rules were written knowing all four faults, and so were the model inputs.

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 (0.000) | 1.000 (0.000) | 0.487 (0.000) | 1.000 (0.000) |
| rules_with_sent_messages | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| rules_with_sent_log_read_late | 1.000 (0.000) | 1.000 (0.000) | 0.575 (0.000) | 1.000 (0.000) |
| logreg | 1.000 (0.040) | 0.472 (0.050) | 0.062 (0.058) | 0.854 (0.046) |
| cnn | 0.459 (0.041) | 0.448 (0.063) | 0.033 (0.036) | 0.028 (0.040) |
