"""Offline descriptive study of past windows and future 30-second outcomes."""
import argparse
import json
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PAST = 30
HORIZON = 30
STRIDE = 61
PIP = 0.0001
FC = {
    "mean": None, "standard_deviation": None, "minimum": None, "maximum": None,
    "abs_energy": None, "absolute_sum_of_changes": None, "mean_abs_change": None,
    "mean_change": None, "autocorrelation": [{"lag": 1}, {"lag": 5}],
    "longest_strike_above_mean": None, "longest_strike_below_mean": None,
    "number_peaks": [{"n": 1}, {"n": 3}],
}

def validate(frame):
    required = {"timestamp_utc", "asset", "mid"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError("Expected timestamp_utc, asset, mid and nonempty data")
    d = frame.copy()
    d["timestamp_utc"] = pd.to_datetime(d.timestamp_utc, utc=True, format="mixed", errors="raise")
    d["mid"] = pd.to_numeric(d.mid, errors="raise")
    if (d.timestamp_utc.isna().any() or d.timestamp_utc.duplicated().any()
        or not d.timestamp_utc.is_monotonic_increasing):
        raise ValueError("Timestamps must be unique, non-null and sorted")
    if d.asset.isna().any() or d.asset.nunique() != 1:
        raise ValueError("Exactly one asset is required")
    if not np.isfinite(d.mid).all() or (d.mid <= 0).any():
        raise ValueError("Prices must be positive and finite")
    return d.reset_index(drop=True)

def past_features(path, timestamp):
    # All values use only historical quotes, including entry.
    delta = np.diff(path)
    signs = np.sign(delta)
    run = 0
    if signs[-1] != 0:
        for sign in signs[::-1]:
            if sign != signs[-1]:
                break
            run += int(sign)
    recent = delta[-10:]
    earlier = delta[:-10]
    scale = np.std(earlier)
    hour = timestamp.hour + timestamp.minute/60 + timestamp.second/3600
    return {
        "acceleration": float(np.mean(delta[-5:]) - np.mean(delta[-10:-5])),
        "retracement_from_high": float(path.max() - path[-1]),
        "rebound_from_low": float(path[-1] - path.min()),
        "terminal_streak": run,
        "compression_ratio": float(np.std(recent) / scale) if scale > 0 else np.nan,
        "volatility": float(np.std(delta)),
        "range_pips": float(np.ptp(path)),
        "hour_utc": hour,
        "clock_sin": float(np.sin(2*np.pi*hour/24)),
        "clock_cos": float(np.cos(2*np.pi*hour/24)),
    }

def build_windows(frame, stride=STRIDE):
    if stride < PAST + HORIZON + 1:
        raise ValueError("Stride must be >=61 to prevent overlapping observations")
    d = validate(frame)
    days = d.timestamp_utc.dt.floor("D")
    dates = days.unique()
    split_time = (dates[-1] if len(dates) > 1 else dates[0] + pd.Timedelta(hours=12))
    meta, long = [], []
    prices = d.mid.to_numpy()
    # Relative integer pipettes avoid floating-point near-tie artifacts for EUR/USD-like data.
    ticks = np.rint(prices * 100000).astype(np.int64)
    times = d.timestamp_utc
    ns = times.astype("int64").to_numpy()
    for i in range(PAST, len(d) - HORIZON, stride):
        lo, hi = i-PAST, i+HORIZON
        if days.iloc[lo] != days.iloc[hi]:
            continue
        if times.iloc[lo] < split_time <= times.iloc[hi]:
            continue
        if not np.all(np.diff(ns[lo:hi+1]) == 1_000_000_000):
            continue
        path = (ticks[lo:i+1] - ticks[lo]) / 10.0
        future = int(ticks[hi] - ticks[i])
        idx = len(meta)
        stamp = times.iloc[i]
        meta.append(dict(id=idx, timestamp_utc=stamp, day=str(days.iloc[i].date()),
                         split="development" if stamp < split_time else "holdout",
                         future_pips=future/10, outcome=int(np.sign(future)),
                         **past_features(path, stamp)))
        long.extend((idx, j, float(v), "relative_price") for j,v in enumerate(path))
        long.extend((idx, j, float(v), "change") for j,v in enumerate(np.diff(path)))
    if not meta:
        raise ValueError("No complete windows")
    return (pd.DataFrame(meta).set_index("id"),
            pd.DataFrame(long, columns=["id", "second", "value", "kind"]))

def associations(windows, feature_names):
    rows = []
    for feature in feature_names:
        row = {"feature": feature}
        for split in ("development", "holdout"):
            part = windows.loc[windows.split == split, [feature, "outcome"]]
            part = part.replace([np.inf, -np.inf], np.nan).dropna()
            n = len(part)
            rho = (float(spearmanr(part[feature], part.outcome).statistic)
                   if n >= 3 and part[feature].nunique() > 1 and part.outcome.nunique() > 1 else np.nan)
            row.update({split+"_n": n, split+"_rho": rho})
        rows.append(row)
    return pd.DataFrame(rows)

def analyze(frame, output):
    from tsfresh import extract_features
    meta, long = build_windows(frame)
    extracted = extract_features(long, column_id="id", column_sort="second",
                                 column_kind="kind", column_value="value",
                                 default_fc_parameters=FC, n_jobs=0,
                                 disable_progressbar=True)
    windows = meta.join(extracted, how="left", validate="one_to_one")
    excluded = {"timestamp_utc", "day", "split", "future_pips", "outcome"}
    features = [name for name in windows if name not in excluded]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    windows.to_csv(output/"windows.csv")
    associations(windows, features).to_csv(output/"associations.csv", index=False)
    summary = {
        "source": "user supplied data; provenance must be verified separately",
        "rows": len(frame), "windows": len(windows), "features": len(features),
        "days": sorted(windows.day.unique().tolist()), "past_seconds": PAST,
        "horizon_seconds": HORIZON, "stride_seconds": STRIDE,
        "counts": {split: {str(k): int(v) for k,v in group.outcome.value_counts().items()}
                   for split,group in windows.groupby("split")},
        "versions": {p: version(p) for p in ("tsfresh", "numpy", "pandas", "scipy")},
        "warning": "Exploratory descriptive results, not evidence of profitable trading."
    }
    (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return windows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, default=Path("results"))
    a = p.parse_args()
    analyze(pd.read_csv(a.input), a.output)

if __name__ == "__main__":
    main()
