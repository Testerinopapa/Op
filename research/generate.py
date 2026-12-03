"""Seeded negative-control EUR/USD-like paths, not actual market prices."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def generate(days=3, seed=42, seconds=86400):
    if days < 1 or not 1 <= seconds <= 86400:
        raise ValueError("Invalid simulation length")
    rng = np.random.default_rng(seed)
    frames = []
    for day in range(days):
        t = np.arange(seconds)
        hour = t / 3600
        scale = np.where((hour >= 7) & (hour < 17), 0.7, 0.3)
        changes = rng.normal(0, scale * 1e-5)
        jumps = rng.random(seconds) < 0.0005
        changes += jumps * rng.normal(0, 6e-5, seconds)
        mid = np.round(1.085 + np.r_[0., np.cumsum(changes[1:])], 5)
        spread = np.where(scale > 0.5, 0.00010, 0.00014)
        start = pd.Timestamp("2026-12-02", tz="UTC") + pd.Timedelta(days=day)
        frames.append(pd.DataFrame(dict(
            timestamp_utc=pd.date_range(start, periods=seconds, freq="s"),
            asset="EURUSD", mid=mid, bid=np.round(mid-spread/2, 5),
            ask=np.round(mid+spread/2, 5), synthetic=1)))
    return pd.concat(frames, ignore_index=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("data/synthetic.csv"))
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    generate(a.days, a.seed).to_csv(a.output, index=False, float_format="%.5f")
    print(a.output)

if __name__ == "__main__":
    main()
