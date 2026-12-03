# Synthetic sensitivity follow-up

After [Phase 2](archive/phase2-run-47175272657.md), test smaller injected shifts of one and two pipettes, equivalent to 0.1 and 0.2 pips. The already published 3- and 8-pipette results are reference points, not independent confirmation of this follow-up.

Two prespecified fresh batches (three seeds each) use the same generator, gates, TSFresh feature and holdout protocol. Each batch has nine primary tests, with Holm correction within the batch. A positive condition is called replicated only if both batches detect the expected direction at adjusted p < .05. Report two-sided random-control rejections regardless of direction. No threshold tuning or selection based on results. This checks repeatability at two selected strengths, not the absolute minimum detectable effect or a general false-positive rate. No real market calibration, financial interpretation or trading implementation.

Run:
```
python -m pip install -r research/phase2_requirements.txt
python research/sensitivity_tests.py
python research/sensitivity.py
```

Outputs in results/sensitivity: replicate counts, batch-level tests, replication summary, manifest. GitHub Actions uploads all outputs. 54 scenario-seed combinations with 800 windows each (43,200 total).
