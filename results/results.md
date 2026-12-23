Runs: 5000 generated, 206 dropped (fault changed nothing), 957 on unused seeds. Train 2303, validation 580, test 954 runs (454 faulty).

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.977 | 0.954 | 0.000 | 1.000 | 1.000 | 1.000 | 0.806 | 1.000 | 0.954 | 0.000 |
| logreg | 0.964 | 0.921 | 0.052 | 0.941 | 1.000 | 0.936 | 0.741 | 1.000 | 0.220 | 0.000 |
| cnn | 0.996 | 0.991 | 0.049 | 0.948 | 1.000 | 0.992 | 0.972 | 1.000 | 0.965 | 0.000 |

Caught per fault at the strict setting (no false alarms on validation):

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.806 | 1.000 |
| logreg | 0.624 | 0.104 | 0.019 | 0.073 |
| cnn | 1.000 | 0.981 | 0.892 | 0.983 |

Control: the faulty test seeds rerun with no fault. Share still flagged:

- rules: 0.000
- logreg: 0.057
- cnn: 0.059

Faults caught when that kind was left out of training and validation, with the false alarm
rate in brackets. The rules were written knowing all four faults, and so were the model inputs.

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 (0.000) | 1.000 (0.000) | 0.806 (0.000) | 1.000 (0.000) |
| logreg | 1.000 (0.048) | 0.224 (0.070) | 0.102 (0.058) | 0.958 (0.052) |
| cnn | 1.000 (0.039) | 0.277 (0.045) | 0.059 (0.036) | 0.434 (0.053) |
