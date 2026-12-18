"""Extra check after the main analysis. Fit shuffled columns to measure added-column variance."""
from pathlib import Path
import sys,json,gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from train import inputs,PARAMS,DESIGN,SEEDS
from evaluate import POOLS
from metrics import daily,paired

def permuted(folder,g,seed):
    x=inputs(folder,g)
    with np.load(folder/'rows.npz') as p:
        days=p["dt"]
    ok=np.flatnonzero(np.isfinite(x[:,-1]))
    rng=np.random.default_rng(seed)
    order=np.lexsort((rng.random(len(ok)),days[ok]))
    assert np.array_equal(days[ok],days[ok[order]])
    x[ok,-1]=x[ok[order],-1]
    return x

def placebo(work,out):
    dest=out/"results"
    g=json.loads((dest/"choice.json").read_text())["choice"]
    names=json.loads((work/"train/manifest.json").read_text())["names"]+["placebo"]
    learn=work/"learn"
    with np.load(learn/"rows.npz") as p:
        y=p["y"].astype(float)
        starts=p["starts"]
    for a,b in zip(starts,np.r_[starts[1:],len(y)]):
        v=y[a:b]
        v[:]=(v-v.mean())/v.std(ddof=1)
    models=[]
    for s in SEEDS:
        x=permuted(learn,g,4200+s)
        dataset=lgb.Dataset(x,label=y,feature_name=names,params=PARAMS)
        model=lgb.train(dict(PARAMS,bagging_seed=301+s),dataset,num_boost_round=DESIGN["rounds"])
        model.save_model(str(out/f"models/placebo_{s}.txt"))
        models.append(model)
        del dataset,x
        gc.collect()
        print("placebo",s,flush=True)
    rows=[]
    for im,m in enumerate(POOLS):
        preds={}
        for s in SEEDS:
            x=permuted(work/m,g,5000+10*im+s)
            preds[f"placebo_{s}"]=models[s].predict(x,num_threads=4)
            del x
        with np.load(work/m/"rows.npz") as p:
            table=daily(p,preds)
        table.to_csv(dest/f"{m}_placebo.csv")
        actual=pd.read_csv(dest/f"{m}_daily.csv",index_col=0,parse_dates=True)
        assert actual.index.equals(table.index)
        gap=np.column_stack([actual[f"{g}_{s}_RankIC"]-table[f"placebo_{s}_RankIC"] for s in SEEDS])
        row=dict(market=m,placebo=table.filter(regex="_RankIC$").to_numpy().mean(),positive_seeds=(gap.mean(0)>0).sum(),**paired(gap.mean(1)))
        rows.append(row)
        print(row,flush=True)
    pd.DataFrame(rows).to_csv(dest/"placebo.csv",index=False)
if __name__=="__main__":
    placebo(*map(Path,sys.argv[1:3]))
