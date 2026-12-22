Runs: 4000 generated, 230 dropped (fault changed nothing). Test: 943 runs, 443 faulty.

| detector | AUC | faults caught | false alarms | precision | amnesia | lost_tail | false_ack | corrupt_entry | strict: caught | strict: false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.973 | 0.946 | 0.000 | 1.000 | 1.000 | 1.000 | 0.800 | 0.980 | 0.946 | 0.000 |
| logreg | 0.916 | 0.788 | 0.056 | 0.926 | 1.000 | 0.491 | 0.691 | 0.980 | 0.084 | 0.000 |
| cnn | 0.988 | 0.977 | 0.051 | 0.945 | 1.000 | 0.950 | 0.979 | 0.980 | 0.879 | 0.001 |

Control: the faulty test seeds rerun with no fault. Share still flagged:

- rules: 0.000
- logreg: 0.054
- cnn: 0.041

Faults caught when that kind was left out of training:

| detector | amnesia | lost_tail | false_ack | corrupt_entry |
|---|---|---|---|---|
| rules | 1.000 | 1.000 | 0.800 | 0.980 |
| logreg | 1.000 | 0.298 | 0.091 | 0.970 |
| cnn | 0.496 | 0.193 | 0.100 | 0.080 |
