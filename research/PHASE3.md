# Phase 3: interaction benchmark

This is an offline synthetic sensitivity study, not trading research evidence from actual markets. The goal is to test whether multivariate feature models can detect a deliberately constructed relationship, rather than assuming that 38 features contain real-market predictive information.

Two independent fixed-seed batches, three seeds each, two sessions per seed, 400 disjoint 61-quote blocks per session. The existing SynForecast random walk supplies noise. Historical net movement and final streak signs are independently sampled. Historical increments are adjusted to make net movement exactly +/-8 pipettes and the last five changes +/-1 pipette each. Future net movement receives an added shift proportional to the product of the two signs (0, 2 or 6 pipettes). Past increments remain identical across strengths for a seed. This construction can also affect other derived features; it does not guarantee every univariate characteristic is uninformative.

Compare four fixed methods:
- Best single-feature decision stump selected using development data only.
- Regularized logistic regression using all 38 features.
- Shallow random forest using all 38 features.
- Known sign-product oracle using the two prespecified historical features (not a learned discovery method).

Development and holdout are separate synthetic sessions. All preprocessing, feature choice and model fitting are restricted to development. Holdout scoring excludes zero future movement and reports exclusions. No trade sizing or real-money metrics. Two-sided binomial tests against 50% and paired exact tests against the single-feature baseline; Holm correction separately within each batch and test family. A paired improvement requires more correct than incorrect disagreements as well as adjusted p < .05. A replicated observation must hold in both batches. Statistical assumptions are justified only by the artificial independent block innovations; no claims of market significance or universal model superiority. The sign-product oracle verifies the construction, not the discovery capability of the forest.

Run:
```
python -m pip install -r research/phase3_requirements.txt
python research/phase3_tests.py
python research/phase3.py
```

Outputs: benchmark.csv and manifest.json. GitHub Actions publishes both and prints summary. 18 scenario-seed combinations and 14,400 total windows.
