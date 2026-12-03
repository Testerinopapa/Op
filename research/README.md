# TSFresh research

Offline research only. No order execution, brokerage integration, or recommendation of trades. Synthetic data cannot establish real-market performance.

## Run

Python 3.11 recommended. From repository root:

```powershell
python -m pip install -r research/requirements.txt
python research/generate.py --output data/synthetic.csv
python research/analyze.py data/synthetic.csv --output results
python -m unittest discover -s research -p "test_*.py"
```

The deterministic generator creates 3 independent synthetic daily paths (86,400 rows per day), using seed 42 by default. This is a new simulation, not an exact reconstruction of the original chat dataset. To analyze the original, supply synthetic_eurusd_1s.csv as the input. The original nine-rule experiment is archived separately for provenance. All data is synthetic; no live prices or IQ Option calibration.

Input columns: timestamp_utc (UTC timestamp), asset (one pair only), mid (positive numeric quote). The generator also includes bid, ask, synthetic. Input must be sorted and unique after parsing. Gaps are not filled: windows crossing a missing second are discarded. At least two UTC dates with complete windows are required for associations; a one-day dataset is split chronologically into two halves instead.

Each example uses 31 quotes from t-30 through t, and the label uses t+30 only. Default stride 61 seconds prevents sharing any quote between adjacent examples. Windows crossing UTC midnight are excluded. Features are derived from the past window only; outcome labels never enter TSFresh. No global imputation. Missing/nonfinite features are excluded pairwise from descriptive calculations. The default preset is small enough for CPU-only machines.

## Seven dissection areas

- Acceleration: change in recent 5-second slope relative to the preceding 5 seconds.
- Exhaustion: signed peak-to-close retracement in the recent price path.
- Streaks: terminal directional tick run, zero changes break runs.
- Compression: recent 10-second standard deviation relative to earlier 20 seconds.
- Rejection: distance from observed high and low.
- Volatility: standard deviation, absolute changes, range.
- Timing: UTC hour and cyclical clock encoding (descriptive, not a causal factor).

TSFresh extracts a selected set of statistical features from relative prices and one-second changes, including autocorrelation, absolute energy, peaks, change magnitude, and longest runs above/below mean.

## Outputs

- windows.csv: timestamp, day, split, historical features, future price change in pips, outcome (-1, 0, +1).
- associations.csv: all feature/target Spearman correlations and pairwise counts for development and holdout periods. No feature optimization or significance claims.
- summary.json: counts, dates, parameters, dependency versions, and outcome distribution. Results include ties.

For multiple days, the final UTC day is holdout; for a single day, split by noon and discard windows crossing the boundary. This is an exploratory check, not proof of predictability. Repeated testing against the same holdout invalidates its independence. A single day and synthetic draws cannot demonstrate market performance. A future protocol would use independently sourced data, multiple untouched days, prespecified hypotheses, and dependence-aware uncertainty estimates.
