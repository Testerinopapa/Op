"""Controlled feature-interaction benchmark; synthetic research only."""
import argparse
import json
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from tsfresh import extract_features
from phase2 import make_market, WINDOW, FEATURE
from analyze import build_windows, FC

BATCHES = {"A": (50261,50262,50263), "B": (60261,60262,60263)}
STRENGTHS = (0,2,6)
BLOCKS=400
MODELS=("best_single", "linear_all", "forest_all", "known_interaction")
META={"timestamp_utc","day","split","future_pips","outcome","seed"}

def interaction_market(strength, seed, blocks=BLOCKS):
    if strength not in STRENGTHS:
        raise ValueError("Unexpected strength")
    base,_=make_market("random",0,seed,blocks)
    rng=np.random.default_rng(seed+500000)
    truth=[]
    for day in range(2):
        start=day*blocks*WINDOW
        end=start+blocks*WINDOW
        prices=np.rint(base.mid.iloc[start:end].to_numpy()*100000).astype(np.int64)
        inc=np.diff(prices,prepend=prices[0])
        for block in range(blocks):
            lo=block*WINDOW
            a,b=rng.choice([-1,1],size=2)
            # Independent signs: net historical change and final directional streak.
            inc[lo+26:lo+31]=b
            target=int(8*a-5*b)
            adjust=target-int(inc[lo+1:lo+26].sum())
            inc[lo+1:lo+26]+=np.diff(np.rint(np.linspace(0,adjust,26)).astype(np.int64))
            shift=int(strength*a*b)
            inc[lo+31:lo+61]+=np.diff(np.rint(np.linspace(0,shift,31)).astype(np.int64))
            truth.append((int(a),int(b),shift))
        base.loc[base.index[start:end],"mid"]=(108500+np.cumsum(inc))/100000
    return base,np.asarray(truth)

def features(strength,seed,blocks=BLOCKS):
    frame,truth=interaction_market(strength,seed,blocks)
    meta,long=build_windows(frame)
    extracted=extract_features(long,column_id="id",column_sort="second",column_kind="kind",
        column_value="value",default_fc_parameters=FC,n_jobs=0,disable_progressbar=True)
    windows=meta.join(extracted,validate="one_to_one")
    if len(windows)!=len(truth):
        raise ValueError("Unexpected window alignment")
    if not np.array_equal(np.sign(windows[FEATURE]),truth[:,0]):
        raise ValueError("Historical direction mismatch")
    if not np.array_equal(np.sign(windows.terminal_streak),truth[:,1]):
        raise ValueError("Historical streak mismatch")
    # Ground-truth labels are not included in the returned features.
    return windows.assign(seed=seed)

def fit_and_score(windows):
    cols=[c for c in windows if c not in META]
    d=windows.loc[(windows.split=="development") & (windows.outcome!=0)]
    h=windows.loc[(windows.split=="holdout") & (windows.outcome!=0)]
    X=d[cols].replace([np.inf,-np.inf],np.nan)
    H=h[cols].replace([np.inf,-np.inf],np.nan)
    y=d.outcome.to_numpy()
    target=h.outcome.to_numpy()
    if len(set(y))!=2 or not len(target):
        raise ValueError("Both development classes and a nonempty holdout are required")
    # Single feature selection on development only, fixed depth and deterministic ties.
    best=None
    for c in cols:
        if X[c].notna().sum()==0:
            continue
        model=make_pipeline(SimpleImputer(strategy="median"),
                            DecisionTreeClassifier(max_depth=1,random_state=11))
        model.fit(X[[c]],y)
        score=float(np.mean(model.predict(X[[c]])==y))
        if best is None or score>best[0]:
            best=(score,c,model)
    _,col,stump=best
    linear=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),
                         StandardScaler(),LogisticRegression(max_iter=1000,random_state=11))
    forest=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),
                         RandomForestClassifier(n_estimators=150,max_depth=5,min_samples_leaf=20,
                                                random_state=11,n_jobs=1))
    linear.fit(X,y)
    forest.fit(X,y)
    def product(frame):
        return (np.sign(frame[FEATURE])*np.sign(frame.terminal_streak)).to_numpy()
    predictions={"best_single":stump.predict(H[[col]]),"linear_all":linear.predict(H),
                 "forest_all":forest.predict(H),"known_interaction":product(h)}
    baseline=predictions["best_single"]==target
    results=[]
    for name,pred in predictions.items():
        correct=pred==target
        wins=int(correct.sum())
        better=int((correct & ~baseline).sum())
        worse=int((~correct & baseline).sum())
        results.append(dict(model=name,selected_single=col,features=len(cols),development=len(y),
                            holdout=len(target),ties_excluded=int((windows.loc[windows.split=="holdout","outcome"]==0).sum()),
                            correct=wins,accuracy=wins/len(target),
                            chance_p=binomtest(wins,len(target),.5).pvalue,
                            better_than_single=better,worse_than_single=worse,
                            paired_p=binomtest(better,better+worse,.5).pvalue if better+worse else 1.))
    return results

def holm(values):
    values=np.asarray(values,dtype=float)
    result=np.empty(len(values))
    running=0.
    for rank,i in enumerate(np.argsort(values)):
        running=max(running,min(1.,(len(values)-rank)*values[i]))
        result[i]=running
    return result

def adjust(rows):
    rows=rows.copy()
    rows["chance_holm"]=np.nan
    rows["paired_holm"]=np.nan
    for _,group in rows.groupby("batch"):
        rows.loc[group.index,"chance_holm"]=holm(group.chance_p)
        paired=group.loc[group.model!="best_single"]
        rows.loc[paired.index,"paired_holm"]=holm(paired.paired_p)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("results/phase3"))
    args=p.parse_args()
    results=[]
    for batch,seeds in BATCHES.items():
        for strength in STRENGTHS:
            data=pd.concat([features(strength,seed) for seed in seeds],ignore_index=True)
            for row in fit_and_score(data):
                results.append(dict(batch=batch,strength=strength,**row))
    rows=adjust(pd.DataFrame(results))
    args.output.mkdir(parents=True,exist_ok=True)
    rows.to_csv(args.output/"benchmark.csv",index=False)
    info={"batches":BATCHES,"strengths_pipettes":STRENGTHS,"blocks":BLOCKS,
          "versions":{p:version(p) for p in ("synforecast","tsfresh","numpy","pandas","scipy","scikit-learn")},
          "warning":"Constructed synthetic interactions only; no inference about financial markets."}
    (args.output/"manifest.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print(rows[["batch","strength","model","selected_single","holdout","accuracy","chance_holm",
                "better_than_single","worse_than_single","paired_holm"]].to_string(index=False))

if __name__=="__main__":
    main()
