Runs: 6000 generated, 428 dropped (fault changed nothing), 1850 on unused seeds. Train 2231, validation 558, test 933 runs (433 faulty).

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.954 | 0.908 | 0.000 | 1.000 | 1.000 | 1.000 | 0.487 | 1.000 | 0.908 | 0.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| rules_with_sent_log_read_late | 0.962 | 0.924 | 0.000 | 1.000 | 1.000 | 1.000 | 0.577 | 1.000 | 0.924 | 0.000 |
| logreg | 0.922 | 0.815 | 0.078 | 0.901 | 1.000 | 0.888 | 0.154 | 1.000 | 0.388 | 0.002 |
| cnn | 0.905 | 0.800 | 0.053 | 0.930 | 1.000 | 0.997 | 0.118 | 0.835 | 0.772 | 0.003 |

Caught per fault at the strict setting (no false alarms on validation):

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.487 | 1.000 |
| rules_with_sent_messages | 1.000 | 1.000 | 1.000 | 1.000 |
| rules_with_sent_log_read_late | 1.000 | 1.000 | 0.577 | 1.000 |
| logreg | 0.872 | 0.064 | 0.000 | 0.486 |
| cnn | 1.000 | 0.975 | 0.017 | 0.821 |

Control: the faulty test seeds rerun with no fault. Share still flagged:

- rules: 0.000
- rules_with_sent_messages: 0.000
- rules_with_sent_log_read_late: 0.000
- logreg: 0.058
- cnn: 0.043
