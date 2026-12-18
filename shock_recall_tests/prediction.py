"""Standalone and paired prediction tests on the same samples that generated the trades."""
from core import *
from metrics import corr
from scipy.stats import rankdata
import gc

def permute(work,out,market,df,reps=5):
    # In addition to the unstratified check, permute inside deciles of expected v3 score.
    learner=lgb.Booster(model_file=str(out/'models/feature.txt'))
    ensemble=models('sum20')
    matrix=inputs(work,market)
    with np.load(work/market/'rows.npz') as p:
        days=p["date"]
        starts=p["starts"][:-2]
        ends=p["starts"][1:-1]
        y=p['y'].astype(float)
    full=[]
    rng=np.random.default_rng(327)
    for k in range(0,len(starts),70):
        j=min(k+70,len(starts))
        a,b=starts[k],ends[j-1]
        x=np.array(matrix[a:b])
        ranks=learner.predict(x[:,:158],num_threads=4)
        feature=x[:,158].copy()
        valid=np.flatnonzero(np.isfinite(feature))
        buckets=np.zeros(len(x),dtype=int)
        for t in range(k,j):
            loc=np.arange(starts[t]-a,ends[t]-a)
            loc=loc[np.isfinite(feature[loc])]
            group=loc[np.argsort(ranks[loc],kind='stable')]
            buckets[group]=10*np.arange(len(group))//len(group)
        dt=days[a:b][valid].astype('int64')
        limits=dt*10+buckets[valid]
        pred=np.empty((b-a,5*reps*2))
        for i in range(2*reps):
            ids=dt if i<reps else limits
            sorted_positions=np.argsort(ids,kind="stable")
            mixed=np.lexsort((rng.random(len(ids)),ids))
            assert np.array_equal(ids[mixed],ids[sorted_positions])
            x[valid[sorted_positions],158]=feature[valid[mixed]]
            for s,tree in enumerate(ensemble):
                pred[:,i*5+s]=tree.predict(x,num_threads=4)
        for t in range(k,j):
            l,u=starts[t],ends[t]
            chunk=np.column_stack([y[l:u],pred[l-a:u-a]])
            tab=pd.DataFrame(chunk[np.isfinite(chunk[:,0])]).rank().to_numpy()
            full.append(corr(tab[:,1:],tab[:,0]).reshape(2,reps,5).mean(axis=2).ravel())
    original=df[[f"sum20{s}_RankIC" for s in SEEDS]].mean(axis=1)
    data=pd.DataFrame(np.stack(full),index=df.index,columns=[g+str(i) for g in ['random','conditional'] for i in range(reps)])
    records=[]
    for g in ['random','conditional']:
        delta=original-data.filter(regex=f'^{g}').mean(axis=1)
        data[g+'_gap']=delta
        records.append(dict(market=market,test=g,**paired(delta)))
    data.to_csv(out/f'results/{market}_permutation.csv')
    print(records,flush=True)
    return records

def main(work,out):
    diffs=[]
    stats=[]
    summary=[]
    held={}
    for market in POOLS:
        with np.load(work/market/'rows.npz') as p, np.load(work/market/'pred.npz') as pred:
            assert np.array_equal(p['date'],pred['date']) and np.array_equal(p["code"],pred["code"])
            ok=np.isfinite(p["y"])
            dt=p['date'][ok]
            if market in MAIN or market=='outside0':
                held[market]=pd.MultiIndex.from_arrays([p['date'],p['code']])
            idx=np.unique(dt,return_index=True)[1]
            rows={'dt':dt,'starts':idx,'y':p['y'][ok]}
            tab=daily(rows,{g+str(s):pred[g+str(s)][ok] for g in MODELS for s in SEEDS+["avg"]})
            assert len(tab)==956
            ref={"outside0":"nonmember"}.get(market,market)
            if market!='outside1':
                old=V3/f"results/{ref}_daily.csv"
                if old.is_file():
                    previous=pd.read_csv(old,index_col=0,parse_dates=True)
                    assert tab.index.equals(previous.index)
                    for group in MODELS:
                        for s in SEEDS:
                            np.testing.assert_allclose(tab[f'{group}{s}_RankIC'],previous[f'{group}_{s}_RankIC'],atol=1e-10)
            stats.append(dict(market=market,codes=len(np.unique(p['code'])),scored=len(p['date']),labels=len(dt),
                         traded_sessions=len(p['starts']),with_label=len(tab),unlabelled=len(p['date'])-len(dt)))
        for metric in ["IC","RankIC"]:
            def scores(g):
                return tab[[f'{g}{s}_{metric}' for s in SEEDS]].to_numpy()
            delta=scores('sum20')-scores('base')
            gap=pd.Series(delta.mean(1),index=tab.index)
            diffs.append(dict(market=market,test=metric,base=scores('base').mean(),v3=scores('sum20').mean(),
                    seed_wins=int((delta.mean(0)>0).sum()),year_wins=int((gap.groupby(gap.index.year).mean()>0).sum()),**paired(gap)))
        tab.to_csv(out/f"results/{market}_scores.csv")
        gc.collect()
    assert held['outside1'].intersection(held['outside0']).empty
    assert held['outside1'].intersection(held['csi1000']).empty
    pd.DataFrame(stats).to_csv(out/'results/samples.csv',index=False)
    pd.DataFrame(diffs).to_csv(out/'results/ranking.csv',index=False)
    print(pd.DataFrame(diffs).round(6).to_string(index=False),flush=True)
    for m in MAIN:
        summary.extend(permute(work,out,m,pd.read_csv(out/f"results/{m}_scores.csv",index_col=0)))
    pd.DataFrame(summary).to_csv(out/'results/perm_summary.csv',index=False)

if __name__=='__main__':
    main(*map(Path,sys.argv[1:3]))
