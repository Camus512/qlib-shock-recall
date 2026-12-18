"""Daily cross-sectional rank correlations, then paired time-series comparisons."""
import numpy as np
import pandas as pd

def corr(x,y):
    x=x-x.mean(axis=0)
    y=y-y.mean()
    denom=np.sqrt(np.sum(x*x,axis=0)*np.dot(y,y))
    return np.divide(np.einsum('ij,i->j',x,y),denom,out=np.full(x.shape[1],np.nan),where=denom>0)

def daily(rows,values):
    dates=rows["dt"]
    start=rows["starts"]
    y=rows["y"].astype(float)
    x=np.column_stack(list(values.values()))
    out=[]
    for a,b in zip(start,np.r_[start[1:],len(y)]):
        v=x[a:b]
        z=y[a:b]
        order=pd.DataFrame(np.column_stack([z,v])).rank().to_numpy()
        out.append(np.r_[corr(v,z),corr(order[:,1:],order[:,0])])
    f=pd.DataFrame(out,index=pd.DatetimeIndex(dates[start].astype('datetime64[ns]'),name="date"),
                   columns=[name+"_"+metric for metric in ["IC","RankIC"] for name in values])
    assert np.isfinite(f).all().all()
    return f

def paired(delta,block=20,n=5000):
    rng=np.random.default_rng(721)
    x=np.asarray(delta,dtype=float)
    assert np.isfinite(x).all()
    i=rng.integers(0,len(x),(n,(len(x)+block-1)//block))
    idx=((i[:,:,None]+np.arange(block))%len(x)).reshape(n,-1)[:,:len(x)]
    lo,hi=np.quantile(x[idx].mean(axis=1),[.025,.975])
    return dict(delta=float(x.mean()),low=float(lo),high=float(hi))
