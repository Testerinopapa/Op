"""Fresh-seed sensitivity experiment for the known synthetic relationships."""
import argparse
import json
from pathlib import Path
from importlib.metadata import version
import pandas as pd
from phase2 import SCENARIOS, evaluate, summarize

BATCHES = {"A": (30261,30262,30263), "B": (40261,40262,40263)}
STRENGTHS = (1,2)

def combine(summaries):
    primary = summaries.loc[(summaries.split=="holdout") & (summaries.cohort=="eligible")].copy()
    primary["rejection"] = primary.holm_p < .05
    result = primary.groupby(["scenario","strength"],as_index=False).agg(
        batches=("batch","nunique"),
        detections=("detected","sum"),
        rejections=("rejection","sum"),
        eligible=("windows","sum"),
        usable=("n","sum"),
        agreements=("agreements","sum"),
        worst_adjusted_p=("holm_p","max"),
    )
    result["replicated"] = (result.batches == len(BATCHES)) & (result.detections == len(BATCHES))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("results/sensitivity"))
    p.add_argument("--blocks",type=int,default=400)
    args=p.parse_args()
    if args.blocks != 400:
        raise ValueError("Prespecified sensitivity experiment requires exactly 400 blocks")
    all_runs, all_summaries = [], []
    for batch,seeds in BATCHES.items():
        records=[]
        for scenario in SCENARIOS:
            for strength in ((0,) if scenario=="random" else STRENGTHS):
                for seed in seeds:
                    records.extend(evaluate(scenario,strength,seed,args.blocks))
        runs=pd.DataFrame(records)
        summary=summarize(runs)
        all_runs.append(runs.assign(batch=batch))
        all_summaries.append(summary.assign(batch=batch))
    runs=pd.concat(all_runs,ignore_index=True)
    summaries=pd.concat(all_summaries,ignore_index=True)
    result=combine(summaries)
    args.output.mkdir(parents=True,exist_ok=True)
    runs.to_csv(args.output/"replicates.csv",index=False)
    summaries.to_csv(args.output/"batch_summary.csv",index=False)
    result.to_csv(args.output/"replication_summary.csv",index=False)
    manifest={"batches":BATCHES,"strengths_pipettes":STRENGTHS,"blocks":args.blocks,
              "versions":{p:version(p) for p in ("synforecast","tsfresh","numpy","pandas","scipy")},
              "criterion":"Both batches detect the expected direction after within-batch Holm correction; random control assessed by two-sided rejection count.",
              "limitation":"Two batches assess repeatability under this artificial generator only; not a formal power curve or market inference."}
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(result.to_string(index=False))

if __name__=="__main__":
    main()
