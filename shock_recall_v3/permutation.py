"""Permute one feature within the same day. Hold missing positions and trees fixed."""
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import sys,json
from metrics import corr,paired
from train import SEEDS,inputs
from evaluate import POOLS

def permute(work,out,markets,reps=5):
    choice=json.loads((out/"results/choice.json").read_text())["choice"]
    records=[]
    for m in markets:
        folder=work/m
        rows=np.load(folder/"rows.npz")
        starts=rows["starts"]
        y=rows['y'].astype(float)
        date=rows["dt"]
        stops=np.r_[starts[1:],len(y)]
        frame=pd.DataFrame(index=pd.to_datetime(date[starts].astype('datetime64[ns]')))
        frame.index.name="date"
        for g in ["v2",choice]:
            rng=np.random.default_rng(327)
            models=[lgb.Booster(model_file=str(out/f"models/{g}_{s}.txt")) for s in SEEDS]
            x=inputs(folder,g)
            scores=[]
            for i in range(0,len(starts),100):
                j=min(i+100,len(starts))
                a,b=starts[i],stops[j-1]
                sub=np.array(x[a:b],copy=True)
                actual=sub[:,-1].copy()
                keep=np.flatnonzero(np.isfinite(actual))
                days=date[a:b][keep]
                pred=np.empty((b-a,len(SEEDS)*(reps+1)),dtype=float)
                for r in range(reps+1):
                    if r:
                        seq=np.lexsort((rng.random(len(keep)),days))
                        assert np.array_equal(days,days[seq])
                        sub[keep,-1]=actual[keep[seq]]
                    for s in SEEDS:
                        pred[:,r*len(SEEDS)+s]=models[s].predict(sub,num_threads=4)
                for t in range(i,j):
                    l,u=starts[t],stops[t]
                    ranks=pd.DataFrame(np.column_stack([y[l:u],pred[l-a:u-a]])).rank().to_numpy()
                    scores.append(corr(ranks[:,1:],ranks[:,0]).reshape(reps+1,len(SEEDS)).mean(axis=1))
            score=np.array(scores)
            for col in range(reps+1):
                frame[g+"_"+str(col)]=score[:,col]
            delta=score[:,0]-score[:,1:].mean(axis=1)
            frame[g+"_gap"]=delta
            rec=dict(market=m,group=g,original=score[:,0].mean(),shuffled=score[:,1:].mean(),**paired(delta))
            records.append(rec)
            print(rec,flush=True)
            del x
        frame.to_csv(out/f"results/{m}_shuffle.csv")
        rows.close()
    pd.DataFrame(records).to_csv(out/"results/permutation.csv",index=False)
if __name__=="__main__":
    permute(*map(Path,sys.argv[1:3]),sys.argv[3:] or POOLS)
