"""Evaluate the fixed choice and its two ablations without refitting or choosing in test."""
from pathlib import Path
import json,sys,gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from train import SEEDS,DESIGN,inputs
from metrics import daily,paired

POOLS=['csi1000','csi300','csi500','nonmember']

def inspect(work,pack):
    res=pack/"results"
    choice=json.loads((res/"choice.json").read_text())
    h=str(choice["horizon"])
    mode=choice["choice"]
    prefix="" if mode.startswith("split") else "add"
    groups=['base','v2',mode,prefix+'cue'+h,prefix+'history'+h]
    names=json.loads((work/"train/manifest.json").read_text())["names"]
    (res/"features.json").write_text(json.dumps(names,indent=2))
    rows=[]; summary=[]; years=[]; comp=[]; coverage=[]
    models={}
    for g in groups:
        for s in SEEDS:
            k=f"{g}_{s}"
            booster=lgb.Booster(model_file=str(pack/f"models/{k}.txt"))
            assert booster.feature_name()==names+([] if g=="base" else [g])
            assert booster.num_trees()==DESIGN["rounds"]
            models[k]=booster
    for m in POOLS:
        folder=work/m
        print('predicting',m,flush=True)
        with np.load(folder/"rows.npz") as p:
            date=p["dt"]
            assert date.min()>=np.datetime64('2023')
            starts=p["starts"]
            pred={}
            for g in groups:
                x=inputs(folder,g)
                vals=x[:,-1]
                if g!="base":
                    coverage.append(dict(market=m,group=g,n=len(x),days=len(starts),stocks=len(np.unique(p["code"])),
                               available=np.isfinite(vals).mean(),zero=(vals==0).mean(),unique=len(np.unique(vals))))
                for s in SEEDS:
                    k=f"{g}_{s}"
                    pred[k]=models[k].predict(x,num_threads=5)
                del x,vals
            tab=daily(p,pred)
            assert len(tab)==len(starts)
            tab.to_csv(res/f"{m}_daily.csv")
            # Independent Qlib verification for one seed in each of the three main groups.
            from qlib.contrib.eva.alpha import calc_ic
            idx=pd.MultiIndex.from_arrays([pd.to_datetime(date.astype("datetime64[ns]")),p["code"]],names=["datetime","instrument"])
            for g in groups[:3]:
                key=g+"_0"
                ic,rank=calc_ic(pd.Series(pred[key],index=idx),pd.Series(p["y"].astype(float),index=idx),dropna=True)
                np.testing.assert_allclose(ic,tab[key+"_IC"],atol=1e-10)
                np.testing.assert_allclose(rank,tab[key+"_RankIC"],atol=1e-10)
            del idx
        scores={}
        for g in groups:
            for s in SEEDS:
                k=f"{g}_{s}"
                imp=models[k].feature_importance('gain')
                rows.append(dict(market=m,group=g,seed=s,IC=tab[k+'_IC'].mean(),RankIC=tab[k+'_RankIC'].mean(),
                            gain_pct=100*imp[-1]/imp.sum() if g!='base' else np.nan))
            scores[g]=tab[[f"{g}_{s}_RankIC" for s in SEEDS]].mean(axis=1)
            summary.append(dict(market=m,group=g,IC=tab[[f"{g}_{s}_IC" for s in SEEDS]].to_numpy().mean(),
                        RankIC=scores[g].mean()))
            for yr,part in scores[g].groupby(scores[g].index.year):
                years.append(dict(market=m,group=g,year=yr,RankIC=part.mean(),days=len(part)))
        for g in groups:
            if g==mode: continue
            gap=scores[mode]-scores[g]
            better=sum(tab[f"{mode}_{s}_RankIC"].mean()>tab[f"{g}_{s}_RankIC"].mean() for s in SEEDS)
            comp.append(dict(market=m,chosen=mode,other=g,**paired(gap),positive_seeds=better,
                             positive_years=(gap.groupby(gap.index.year).mean()>0).sum()))
        print(m,{k:round(v.mean(),7) for k,v in scores.items()},flush=True)
        del pred
        gc.collect()
    for name,items in [("seeds",rows),("summary",summary),("yearly",years),("differences",comp),("coverage",coverage)]:
        pd.DataFrame(items).to_csv(res/f"{name}.csv",index=False)
    print(pd.DataFrame(comp).round(6).to_string(index=False))
if __name__=="__main__":
    inspect(*map(Path,sys.argv[1:3]))
