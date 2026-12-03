# Weak-signal sensitivity results

[Verified run](https://github.com/Testerinopapa/Op/actions/runs/47175744248), commit dc7b437ff3e02150d08ebf110d49518750e99d6d. All steps and the sensitivity regression test passed. Results transcribed from workflow job logs.

| Scenario | Injected pipettes | Eligible | Usable | Past/future agreement | Batches detected | Worst adjusted p |
|---|---:|---:|---:|---:|---:|---:|
| Momentum | 1 | 2400 | 2090 | 1199 | 2/2 | 4.356377e-05 |
| Momentum | 2 | 2400 | 2078 | 1339 | 2/2 | 4.298759e-18 |
| Random | 0 | 2400 | 2084 | 1053 | 0/2 | 0.9753356 |
| Rare event | 1 | 229 | 219 | 128 | 0/2 | 0.5092102 |
| Rare event | 2 | 229 | 212 | 138 | 1/2 | 0.1452260 |
| Reversal | 1 | 2400 | 2074 | 897 | 2/2 | 0.0008263310 |
| Reversal | 2 | 2400 | 2080 | 747 | 2/2 | 2.064580e-17 |
| Volatility gate | 1 | 1244 | 1158 | 621 | 0/2 | 0.4813827 |
| Volatility gate | 2 | 1244 | 1079 | 621 | 2/2 | 0.004725321 |

One pipette equals 0.1 pip. Reversal classification uses the complement of agreement. Neither random-control batch rejected the two-sided null. Five of eight positive conditions replicated. Rare-event cohorts contain fewer eligible observations; lack of replication is not proof of absence. The prior 3-pipette results used different seeds and are reference points, not direct matched comparisons. The experiment is not a real-market inference or an estimate of minimum detectable effect in general.
