"""Controlled synthetic sensitivity study; not a live-market predictor."""
import argparse
import json
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from tsfresh import extract_features
from synforecast.generators import RandomWalkGenerator
from analyze import build_windows, FC

SEEDS = (20261, 20262, 20263)
SCENARIOS = ("random", "momentum", "reversal", "volatility_gate", "rare_event")
STRENGTHS = (3, 8)  # total added future pipettes; not market-calibrated
WINDOW = 61
FEATURE = "relative_price__mean_change"

def make_market(scenario, strength, seed, blocks=400):
    if scenario not in SCENARIOS or strength < 0 or not 1 <= blocks <= 1400:
        raise ValueError("Invalid scenario, strength or blocks")
    n = blocks * WINDOW
    gen = RandomWalkGenerator(min_length=n, max_length=n, freq="s",
                              drift=0.0, volatility=1.0, start_value=0.0, seed=seed)
    raw = gen.generate(n_series=2, n_jobs=1)
    frames, truth = [], []
    rng = np.random.default_rng(seed+100000)
    for day, (_, group) in enumerate(raw.groupby("unique_id", observed=True, sort=True)):
        y = group.sort_values("ds").y.to_numpy()
        if len(y) != n or not np.isfinite(y).all():
            raise ValueError("Unexpected SynForecast output")
        # Integer pipette increments preserve an exact, symmetric rounding model.
        increments = np.rint(np.diff(y, prepend=y[0])).astype(np.int64)
        for block in range(blocks):
            lo = block*WINDOW
            entry = lo+30
            # Exogenously vary noise magnitude in the volatility-gated control.
            if scenario == "volatility_gate" and rng.random() < 0.5:
                increments[lo+1:lo+61] *= 2
            past = increments[lo+1:entry+1]
            direction = int(np.sign(past.sum()))
            eligible = (np.std(past/10) >= 0.15-1e-9 if scenario == "volatility_gate"
                        else abs(past.sum()) >= 10 if scenario == "rare_event" else True)
            injected = 0 if scenario == "random" or not eligible else direction*strength
            if scenario == "reversal":
                injected *= -1
            # Distribute the total shift over the future 30 seconds only.
            offset = np.rint(np.linspace(0, injected, 31)).astype(np.int64)
            increments[entry+1:entry+31] += np.diff(offset)
            truth.append(dict(day_index=day, block=block, eligible=bool(eligible),
                              past_direction=direction, injected_pipettes=injected))
        ticks = 108500 + np.cumsum(increments)
        start = pd.Timestamp("2026-01-05", tz="UTC") + pd.Timedelta(days=day)
        frames.append(pd.DataFrame({"timestamp_utc": pd.date_range(start, periods=n, freq="s"),
                                    "asset":"EURUSD", "mid":ticks/100000, "synthetic":1}))
    if len(frames) != 2:
        raise ValueError("Expected two independent synthetic series")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(truth)

def evaluate(scenario, strength, seed, blocks):
    frame, truth = make_market(scenario, strength, seed, blocks)
    meta, long = build_windows(frame)
    extracted = extract_features(long, column_id="id", column_sort="second", column_kind="kind",
                                 column_value="value", default_fc_parameters=FC,
                                 n_jobs=0, disable_progressbar=True)
    windows = meta.join(extracted, validate="one_to_one")
    # Validate exact correspondence rather than silently trusting row order.
    stamp = windows.timestamp_utc
    day = (stamp.dt.floor("D") - pd.Timestamp("2026-01-05", tz="UTC")).dt.days
    seconds = stamp.dt.hour*3600 + stamp.dt.minute*60 + stamp.dt.second
    if not ((seconds-30)%WINDOW == 0).all():
        raise ValueError("Window alignment mismatch")
    windows = windows.assign(day_index=day, block=(seconds-30)//WINDOW)
    windows = windows.merge(truth, on=["day_index","block"],
                            validate="one_to_one", suffixes=("", "_truth"))
    if len(windows) != 2*blocks or not np.array_equal(np.sign(windows[FEATURE]), windows.past_direction):
        raise ValueError("Feature/ground-truth mismatch")
    gate = (windows.volatility >= 0.15-1e-9 if scenario == "volatility_gate"
            else windows[FEATURE].abs()*300 >= 10-1e-9 if scenario == "rare_event"
            else pd.Series(True,index=windows.index))
    if not np.array_equal(gate.to_numpy(), windows.eligible.to_numpy()):
        # Compare exact thresholds without floating-point boundary surprises.
        raise ValueError("Gate mismatch")
    records=[]
    for split, part in windows.groupby("split"):
        for cohort, mask in (("eligible", gate.loc[part.index]), ("ineligible", ~gate.loc[part.index])):
            selected=part.loc[mask]
            usable=selected[(selected[FEATURE]!=0)&(selected.outcome!=0)]
            agreement=int((np.sign(usable[FEATURE])==usable.outcome).sum())
            records.append(dict(scenario=scenario,strength=strength,seed=seed,split=split,
                                cohort=cohort,windows=len(selected),n=len(usable),
                                agreements=agreement))
    return records

def summarize(rows):
    pooled=(rows.groupby(["scenario","strength","split","cohort"],as_index=False)
            [["windows","n","agreements"]].sum())
    pooled["agreement_rate"]=pooled.agreements/pooled.n.replace(0,np.nan)
    pooled["p_value"]=np.nan
    pooled["holm_p"]=np.nan
    pooled["detected"]=False
    # Prespecified primary family: eligible holdout cohorts only. Two-sided exact tests.
    primary=pooled.index[(pooled.split=="holdout")&(pooled.cohort=="eligible")&(pooled.n>0)]
    for i in primary:
        pooled.loc[i,"p_value"]=binomtest(int(pooled.loc[i,"agreements"]),int(pooled.loc[i,"n"]),.5).pvalue
    ordered=sorted(primary,key=lambda i:pooled.loc[i,"p_value"])
    running=0.
    for rank,i in enumerate(ordered):
        running=max(running,min(1.,(len(ordered)-rank)*pooled.loc[i,"p_value"]))
        pooled.loc[i,"holm_p"]=running
        rate=pooled.loc[i,"agreement_rate"]
        correct_direction=(rate<.5 if pooled.loc[i,"scenario"]=="reversal" else rate>.5)
        pooled.loc[i,"detected"]=bool(running<.05 and correct_direction)
    return pooled

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("results/phase2"))
    p.add_argument("--blocks",type=int,default=400)
    args=p.parse_args()
    records=[]
    for scenario in SCENARIOS:
        for strength in ((0,) if scenario=="random" else STRENGTHS):
            for seed in SEEDS:
                records.extend(evaluate(scenario,strength,seed,args.blocks))
    runs=pd.DataFrame(records)
    summary=summarize(runs)
    args.output.mkdir(parents=True,exist_ok=True)
    runs.to_csv(args.output/"replicates.csv",index=False)
    summary.to_csv(args.output/"summary.csv",index=False)
    info={"seeds":SEEDS,"blocks_per_day":args.blocks,"versions":{p:version(p) for p in ("synforecast","tsfresh","numpy","pandas","scipy")},
          "primary":"eligible holdout cohorts; Holm-corrected two-sided binomial tests",
          "limitation":"Synthetic detection sensitivity only; no inference about real markets."}
    (args.output/"manifest.json").write_text(json.dumps(info,indent=2)+"\n")
    print(summary.loc[(summary.split=="holdout")&(summary.cohort=="eligible")].to_string(index=False))

if __name__=="__main__":
    main()
