# Phase 2: known-ground-truth controls

Uses [Nixtla SynForecast](https://github.com/Nixtla/synforecast) version 0.2.0 (alpha), RandomWalkGenerator, and the existing TSFresh feature extraction. The generator supplies noise; custom forward-only interventions establish known directional ground truth. No GutenTAG dependency yet: anomalies alone do not imply a directional relationship.

From repository root:

```
python -m pip install -r research/phase2_requirements.txt
python -m unittest discover -s research -p 'test_*.py'
python research/phase2_tests.py
python research/phase2.py
```

Three fixed seeds, two independent synthetic sessions per seed, 400 disjoint 61-quote blocks per session. Each session represents roughly 6.8 hours, not a complete trading day. Development and holdout are separate sessions. Each block has 30 historical increments, then 30 future increments. Integer pipette noise comes from SynForecast; intervention shifts only future increments. No real market calibration. Synthetic timestamps are labels only.

| Scenario | Ground truth |
| --- | --- |
| random | No shift |
| momentum | Future shift follows historical net change |
| reversal | Future shift opposes historical net change |
| volatility_gate | Shift follows historical net change only when observed volatility >= 0.15 pips; alternating noise scales are randomly assigned per block, not a fitted Markov regime |
| rare_event | Shift follows historical net change only when absolute historical move >= 1 pip |

Two nonzero strengths: 3 and 8 pipettes added across 30 future seconds. These are arbitrary positive controls, not realistic expected returns. Prespecified TSFresh feature is relative_price__mean_change, not a post-hoc feature search. Past sign and gate are checked against exact simulator truth. Directional agreement excludes zero historical moves and zero outcomes; counts remain visible. Primary tests use only eligible holdout windows, two-sided exact binomial null 0.5 and Holm adjustment across the nine conditions. Disjoint increments and symmetric integer rounding justify the idealized null under the generator assumptions, not in actual markets. Development and ineligible cohorts are descriptive. Shared noise across scenarios makes comparisons paired; Holm does not require independent tests. A single negative control does not estimate a general false-positive rate. The fixed seeds must not be tuned to improve results.

Outputs: replicates.csv, summary.csv, manifest.json; GitHub workflow also publishes the tables in logs. Detection is not a trading recommendation, and does not validate the other TSFresh features or general nonlinear pattern discovery.
